"""Phase 3: final evaluation with the FROZEN configuration (synthetic test + experimental).

Verifies the frozen config hash and the method-code hashes first; refuses on mismatch.
No parameter is selected here. All candidates are reported as pre-specified ablations.
"""
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trust_atoms import core, pipeline as pl, reliability as rel  # noqa: E402
from atoms_challenge.data import read_sample  # noqa: E402
from atoms_challenge.metrics import match_coordinates, pooled  # noqa: E402

T0 = time.time()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
CFG = ROOT / "config/frozen_config.json"
expected = (ROOT / "config/frozen_config.sha256").read_text().split()[0]
if sha(CFG) != expected:
    sys.exit("REFUSE: frozen_config.json hash mismatch")
cfg = json.loads(CFG.read_text())
for rel_path, h in cfg["method_code_sha256"].items():
    if sha(ROOT / rel_path) != h:
        sys.exit(f"REFUSE: method code changed after freeze: {rel_path}")
sel = cfg["selected_method"]
assert sel in core.CANDIDATES, "selected method definition changed"
FINAL = sel["name"]
assert core.FUSION_RADIUS == cfg["fusion"]["radius_px"] and core.TAU == cfg["confidence"]["tau_px"]

DATASETS = [("synthetic_test", ROOT / "data/prepared/ladder-30", "test", 252, 21),
            ("experimental", ROOT / "data/prepared/experimental", "test", 10, 10)]
METHODS = [c["name"] for c in core.CANDIDATES] + ["raw"]


def column_level(dataset, rows, views, matches):
    """Evaluation-only column analysis: does cross-view disagreement flag GT errors?"""
    recs = []
    for r in rows:
        k = r["image_id"]
        _, truth = read_sample(dataset, r)
        pairs, dist, ru, gu = matches[k]
        per_view = {}
        for view in ("raw", "gaussian"):
            xy = views[k][view]["xy"]
            tp = np.zeros(len(xy), bool); err = np.full(len(xy), np.nan)
            if len(xy) and len(truth):
                p, d = match_coordinates(xy, truth, pl.GT_TOLERANCE)
                tp[p[:, 0]] = True; err[p[:, 0]] = d
            per_view[view] = (tp, err)
        disp_r = {int(i): float(d) for (i, _), d in zip(pairs, dist)}
        disp_g = {int(j): float(d) for (_, j), d in zip(pairs, dist)}
        partner_g = {int(i): int(j) for i, j in pairs}
        for view, disp in (("raw", disp_r), ("gaussian", disp_g)):
            tp, err = per_view[view]
            for i, (x, y) in enumerate(views[k][view]["xy"]):
                rec = {"image_id": k, "group_id": r["group_id"], "noise_level": r["noise_level"],
                       "view": view, "idx": i, "x": float(x), "y": float(y),
                       "per_column_conf": float(views[k][view]["confidence"][i]),
                       "cross_view": "matched" if i in disp else f"{view}_only",
                       "displacement_px": disp.get(i, ""), "is_tp": bool(tp[i]),
                       "gt_error_px": "" if np.isnan(err[i]) else float(err[i])}
                if view == "raw" and i in partner_g:
                    rec["partner_is_tp"] = bool(per_view["gaussian"][0][partner_g[i]])
                recs.append(rec)
    return recs


def summarize_columns(recs):
    out = {}
    for view in ("raw", "gaussian"):
        for cv in ("matched", f"{view}_only"):
            sub = [r for r in recs if r["view"] == view and r["cross_view"] == cv]
            n = len(sub); fp = sum(not r["is_tp"] for r in sub)
            out[f"{view}:{cv}"] = {"n": n, "fp": fp, "fp_rate": fp / n if n else None}
    agreed = [r for r in recs if r["view"] == "raw" and r["cross_view"] == "matched"]
    out["agreed_pairs"] = len(agreed)
    out["agreed_pairs_both_fp"] = sum((not r["is_tp"]) and (not r["partner_is_tp"]) for r in agreed)
    out["agreed_pairs_one_fp"] = sum(r["is_tp"] != r["partner_is_tp"] for r in agreed)
    g = [r for r in recs if r["view"] == "gaussian" and r["cross_view"] == "matched" and r["is_tp"]]
    if len(g) >= 3:
        d = np.array([r["displacement_px"] for r in g]); e = np.array([r["gt_error_px"] for r in g])
        from scipy.stats import spearmanr
        out["gaussian_matched_tp"] = {
            "n": len(g), "spearman_displacement_vs_gt_error": float(spearmanr(d, e).statistic),
            "mean_gt_error_stable(d<=tau)": float(e[d <= core.TAU].mean()) if (d <= core.TAU).any() else None,
            "mean_gt_error_unstable(d>tau)": float(e[d > core.TAU].mean()) if (d > core.TAU).any() else None,
            "n_stable": int((d <= core.TAU).sum()), "n_unstable": int((d > core.TAU).sum())}
    return out


def strata(per, rows_meta, key):
    by = defaultdict(list)
    for r in per:
        by[rows_meta[r["image_id"]][key]].append(r)
    return {k: {**pooled(v), "n_failures": sum(x["f1"] < rel.MIN_F1 for x in v)} for k, v in sorted(by.items())}


results = {"frozen_config_sha256": expected, "final_method": FINAL}
for ds_name, data, split, n_img, n_grp in DATASETS:
    OUT = ROOT / "outputs" / ds_name
    rows, views, det = pl.detect_split(data, split, OUT / "view_predictions.csv")
    assert len(rows) == n_img and len({r["group_id"] for r in rows}) == n_grp
    if ds_name == "synthetic_test":
        assert {r["group_id"] for r in rows} == set(cfg["data"]["test_groups"])
    meta = {r["image_id"]: r for r in rows}
    matches = pl.all_matches(views)
    scores = pl.all_scores(views, matches)
    outputs = pl.method_outputs(views, matches)
    off_g = {k: s["official_gaussian"] for k, s in scores.items()}
    off_r = {k: s["official_raw"] for k, s in scores.items()}

    # ---- full-set table for all pre-specified methods (ablation; official evaluator)
    table, per_image = {}, {}
    for m in METHODS:
        table[m], per_image[m] = pl.score_method(data, split, rows, outputs[m],
                                                 off_r if m == "raw" else off_g, OUT / "methods" / m)
        if ds_name == "synthetic_test":
            table[m]["grouped_bootstrap_ci"] = rel.pooled_grouped_ci(per_image[m])

    # ---- reliability: all rankings on the SAME final predictions
    score_maps = {s: {k: scores[k][s] for k in scores} for s in rel.SCORES}
    relres = {}
    for s, smap in score_maps.items():
        summ, per = pl.score_method(data, split, rows, outputs[FINAL], smap, OUT / "final" / s)
        relres[s] = {"official_curve": json.loads((OUT / "final" / s / "official_eval/summary.json").read_text())
                     ["methods"]["participant"]["selective"],
                     "fine_curve": rel.curve_with_scores(per, smap, rel.FINE_FRACTIONS),
                     "ties": rel.tie_stats(smap),
                     "tiebreak_random_official": rel.random_tiebreak_curve(per, smap),
                     "tiebreak_random_fine": rel.random_tiebreak_curve(per, smap, n=200, fractions=rel.FINE_FRACTIONS),
                     "spearman_f1": rel.spearman_grouped(per, smap, "f1"),
                     "spearman_mean_error": rel.spearman_grouped(per, smap, "mean_error_px")}
    final_per = per_image[FINAL]
    relres["random"] = {"official_curve": rel.random_ranking_curve(final_per),
                        "fine_curve": rel.random_ranking_curve(final_per, n=1000, fractions=rel.FINE_FRACTIONS)}

    # ---- per-image table (final method + raw/gaussian context + scores)
    per_rows = []
    for r in rows:
        k = r["image_id"]
        f = next(x for x in final_per if x["image_id"] == k)
        rw = next(x for x in per_image["raw"] if x["image_id"] == k)
        un = next(x for x in per_image["union"] if x["image_id"] == k)
        per_rows.append({"image_id": k, "group_id": r["group_id"], "noise_level": r["noise_level"],
                         **{f"final_{c}": f[c] for c in ("tp", "fp", "fn", "f1", "mean_error_px", "median_error_px")},
                         "final_failure": f["f1"] < rel.MIN_F1,
                         **{f"raw_{c}": rw[c] for c in ("tp", "fp", "fn", "f1", "mean_error_px")},
                         **{f"union_{c}": un[c] for c in ("tp", "fp", "fn", "f1", "mean_error_px")},
                         **scores[k]})
    core.write_csv(OUT / "per_image_final.csv", per_rows)

    # ---- strata: per-noise and per-scene (pooled within stratum)
    strat = {m: {"by_noise": strata(per_image[m], meta, "noise_level"),
                 "by_scene": strata(per_image[m], meta, "group_id")} for m in ("raw", "gaussian_only", "union")}
    noise_scores, within_noise = {}, {}
    if ds_name == "synthetic_test":
        levels = sorted({r["noise_level"] for r in rows})
        for lv in levels:
            ids = [r["image_id"] for r in rows if r["noise_level"] == lv]
            noise_scores[lv] = {s: float(np.mean([scores[k][s] for k in ids])) for s in rel.SCORES}
            sub = [x for x in final_per if x["image_id"] in set(ids)]
            within_noise[lv] = {s: {"rho_f1": rel._spearman([scores[x["image_id"]][s] for x in sub], [x["f1"] for x in sub]),
                                    "rho_error": rel._spearman([scores[x["image_id"]][s] for x in sub if x["mean_error_px"] is not None],
                                                               [x["mean_error_px"] for x in sub if x["mean_error_px"] is not None])}
                                for s in ("official_gaussian", "combined", "agreement")}
        scene_f1 = {m: [v["f1"] for v in strat[m]["by_scene"].values()] for m in strat}
        scene_err = {m: [v["mean_error_px"] for v in strat[m]["by_scene"].values()] for m in strat}
        scene_var = {m: {"f1_min": min(scene_f1[m]), "f1_median": float(np.median(scene_f1[m])), "f1_max": max(scene_f1[m]),
                         "err_min": min(scene_err[m]), "err_median": float(np.median(scene_err[m])), "err_max": max(scene_err[m])}
                     for m in strat}
    else:
        scene_var = None

    # ---- column-level (evaluation-only) and diagnostics
    recs = column_level(data, rows, views, matches)
    core.write_csv(OUT / "column_level.csv", recs, ["image_id", "group_id", "noise_level", "view", "idx", "x", "y",
                                                    "per_column_conf", "cross_view", "displacement_px", "is_tp",
                                                    "gt_error_px", "partner_is_tp"])
    col_sum = summarize_columns(recs)
    col_by_image = {}
    if ds_name == "experimental":
        for r in rows:
            col_by_image[r["image_id"]] = summarize_columns([x for x in recs if x["image_id"] == r["image_id"]])

    results[ds_name] = {
        "detection": det, "methods_table": table, "reliability": relres,
        "strata": strat, "noise_mean_scores": noise_scores, "within_noise_spearman": within_noise,
        "scene_variation": scene_var, "column_level_summary": col_sum, "column_level_by_image": col_by_image,
        "confidence_distributions": pl.confidence_distributions(views, matches),
        "nn_diagnostic": {m: pl.nn_diagnostic(outputs[m]) for m in [c["name"] for c in core.CANDIDATES]},
        "cross_view_pooled": {k: int(sum(s[k] for s in scores.values())) for k in
                              ("n_raw", "n_gaussian", "n_matched", "n_raw_only", "n_gaussian_only")},
    }
    print(f"{ds_name}: done ({time.time() - T0:.1f}s)", flush=True)

results["runtime_s"] = round(time.time() - T0, 2)
pl.dump(ROOT / "outputs/final_results.json", results)
pl.dump(ROOT / "logs/final_evaluation.json", {"runtime_s": results["runtime_s"], "config_sha256": expected,
                                              "final_method": FINAL,
                                              "detection": {d: results[d]["detection"] for d in ("synthetic_test", "experimental")}})
print(json.dumps({"runtime_s": results["runtime_s"]}))
