"""Path B: independent recomputation of the scientific predictions and evaluation metrics
from the prepared NPZ data, into a FRESH directory, followed by an exact comparison with the
cached results.

Usage (from the michack3 directory):
    python -I -B scripts/reproduce_all.py --out reproduction/run1 [--include-replication]

What is recomputed (nothing is read from the cached outputs except for the final comparison):
  * both detector views (Raw, Gaussian sigma=1) for every image, from data/prepared/*.npz;
  * cross-view matching, image scores, all pre-specified fusion candidates;
  * official evaluation (unmodified starter evaluator) of every candidate;
  * the frozen selection rule on grouped synthetic validation (must re-select the frozen method);
  * synthetic-test and experimental tables, selective curves, Spearman + grouped bootstrap;
  * optionally the 470-scene held-out replication (methods, curves, Spearman, within-noise).

Not recomputed here (descriptive post-hoc analyses; regenerate with s09/s06 if needed):
column-level AUROC, border/ROI analysis, saturation analysis, figures.

Safety: reads only config/, src/, starter/src/ and data/prepared/. Writes only below --out,
which must not exist yet and must not be an original output directory. Never opens .pkl/.pth.
"""
import argparse
import hashlib
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trust_atoms import core, pipeline as pl, reliability as rel  # noqa: E402
from atoms_challenge.metrics import pooled  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, help="new directory for recomputed outputs (must not exist)")
ap.add_argument("--include-replication", action="store_true", help="also recompute the 5640-image replication (~4-5 min)")
args = ap.parse_args()
OUT = Path(args.out).resolve()
protected = [ROOT / "outputs" / d for d in ("validation", "synthetic_test", "experimental", "replication",
                                             "figures", "tables", "posthoc", "regression_experimental")]
if OUT.exists():
    sys.exit(f"REFUSE: {OUT} already exists; choose a new directory (originals are never overwritten)")
if any(OUT == p or p in OUT.parents for p in protected) or OUT == ROOT / "outputs":
    sys.exit(f"REFUSE: {OUT} is inside an original output directory")
OUT.mkdir(parents=True)

T0 = time.time()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
report = {"out": str(OUT), "checks": {}, "comparisons": {}, "python": sys.version, "executable": sys.executable}

# ---------------------------------------------------------------- 1. integrity of the frozen method
cfg_hash = sha(ROOT / "config/frozen_config.json")
report["checks"]["frozen_config_sha256"] = cfg_hash
report["checks"]["frozen_config_hash_ok"] = cfg_hash == (ROOT / "config/frozen_config.sha256").read_text().split()[0]
cfg = json.loads((ROOT / "config/frozen_config.json").read_text())
report["checks"]["method_code_hash_ok"] = {p: sha(ROOT / p) == h for p, h in cfg["method_code_sha256"].items()}
report["checks"]["selected_definition_unchanged"] = cfg["selected_method"] in core.CANDIDATES
report["checks"]["radius_tau_unchanged"] = (core.FUSION_RADIUS == cfg["fusion"]["radius_px"]
                                            and core.TAU == cfg["confidence"]["tau_px"])
if not (report["checks"]["frozen_config_hash_ok"] and all(report["checks"]["method_code_hash_ok"].values())
        and report["checks"]["selected_definition_unchanged"] and report["checks"]["radius_tau_unchanged"]):
    pl.dump(OUT / "reproduction_report.json", report)
    sys.exit("REFUSE: frozen configuration or method code does not match its recorded hash")
FROZEN = cfg["selected_method"]["name"]


# ---------------------------------------------------------------- helpers
def canon(obj):
    """JSON round trip with the same serializer used for the cached results."""
    return json.loads(json.dumps(obj, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))


def diff(a, b, path="", out=None, tol=0.0):
    """Exact structural comparison; numbers equal if |a-b| <= tol (default exact)."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append({"path": f"{path}/{k}", "issue": "missing key", "in_recomputed": k in a})
            else:
                diff(a[k], b[k], f"{path}/{k}", out, tol)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append({"path": path, "issue": f"length {len(a)} vs {len(b)}"})
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, tol)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not ((isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b))
                or abs(a - b) <= tol):
            out.append({"path": path, "recomputed": a, "cached": b, "abs_diff": abs(a - b)})
    elif a != b:
        out.append({"path": path, "recomputed": a, "cached": b})
    return out


def compare_json(name, recomputed, cached):
    d = diff(canon(recomputed), canon(cached))
    report["comparisons"][name] = {"identical": not d, "n_differences": len(d), "first_differences": d[:10]}


def compare_files(name, new_dir, old_dir, patterns):
    """Byte-for-byte comparison of every recomputed CSV against the cached file of the same name."""
    res = {"n_files": 0, "n_identical": 0, "different": [], "missing_in_cache": []}
    for pat in patterns:
        for f in sorted(new_dir.glob(pat)):
            rel_path = f.relative_to(new_dir)
            old = old_dir / rel_path
            res["n_files"] += 1
            if not old.exists():
                res["missing_in_cache"].append(str(rel_path))
            elif f.read_bytes() == old.read_bytes():
                res["n_identical"] += 1
            else:
                res["different"].append(str(rel_path))
    res["all_identical"] = res["n_files"] > 0 and res["n_identical"] == res["n_files"]
    report["comparisons"][name] = res


def prepare(data, split, outdir):
    rows, views, det = pl.detect_split(data, split, outdir / "view_predictions.csv")
    assert not det["reused_cache"], "fresh directory expected"
    matches = pl.all_matches(views)
    scores = pl.all_scores(views, matches)
    return rows, views, matches, scores, pl.method_outputs(views, matches), det


def reliability_block(data, split, rows, outputs_final, final_per, scores, score_names, outdir, official_from_eval,
                      tiebreak_fine, n_tb):
    relres = {}
    for s in score_names:
        smap = {k: scores[k][s] for k in scores}
        if official_from_eval:  # as in s03: official evaluator on the final predictions with this ranking
            summ, per = pl.score_method(data, split, rows, outputs_final, smap, outdir / "final" / s)
            off = json.loads((outdir / "final" / s / "official_eval/summary.json").read_text())["methods"]["participant"]["selective"]
        else:  # as in s08: predictions written, curve computed with the official selective_curve
            pl.write_predictions(outdir / "final" / s / "predictions.csv", rows, outputs_final, smap)
            per, off = final_per, rel.curve_with_scores(final_per, smap)
        relres[s] = {"official_curve": off,
                     "fine_curve": rel.curve_with_scores(per, smap, rel.FINE_FRACTIONS),
                     "ties": rel.tie_stats(smap),
                     "tiebreak_random_official": rel.random_tiebreak_curve(per, smap, n=n_tb),
                     "spearman_f1": rel.spearman_grouped(per, smap, "f1"),
                     "spearman_mean_error": rel.spearman_grouped(per, smap, "mean_error_px")}
        if tiebreak_fine:
            relres[s]["tiebreak_random_fine"] = rel.random_tiebreak_curve(per, smap, n=200, fractions=rel.FINE_FRACTIONS)
    return relres


def strata(per, meta, key):
    by = defaultdict(list)
    for r in per:
        by[meta[r["image_id"]][key]].append(r)
    return {k: {**pooled(v), "n_failures": sum(x["f1"] < rel.MIN_F1 for x in v)} for k, v in sorted(by.items())}


CSV_PATTERNS = ["view_predictions.csv", "methods/*/predictions.csv", "methods/*/official_eval/*.csv",
                "final/*/predictions.csv", "final/*/official_eval/*.csv"]
POOLED_KEYS = ("n_raw", "n_gaussian", "n_matched", "n_raw_only", "n_gaussian_only")

# ---------------------------------------------------------------- 2. validation + selection rule
t = time.time()
data30 = ROOT / "data/prepared/ladder-30"
vout = OUT / "validation"
rows, views, matches, scores, outputs, det = prepare(data30, "validation", vout)
off_g = {k: s["official_gaussian"] for k, s in scores.items()}
off_r = {k: s["official_raw"] for k, s in scores.items()}
table = {}
for m in [c["name"] for c in core.CANDIDATES] + ["raw"]:
    table[m], _ = pl.score_method(data30, "validation", rows, outputs[m], off_r if m == "raw" else off_g, vout / "methods" / m)
cand = [c["name"] for c in core.CANDIDATES]
groups = core.merge_identical({n: {k: outputs[n][k][0] for k in outputs[n]} for n in cand})
simp = {c["name"]: c["simplicity"] for c in core.CANDIDATES}
reps = [min(g, key=lambda n: simp[n]) for g in groups]
selected, trace = core.select_candidate(
    [{"name": n, "simplicity": simp[n], "f1": table[n]["f1"], "mean_error_px": table[n]["mean_error_px"]} for n in reps])
trace["identical_policy_groups"] = groups
trace["representatives"] = reps
report["checks"]["validation_reselects_frozen_method"] = selected == FROZEN
report["checks"]["reselected"] = selected
cached_val = json.loads((ROOT / "outputs/validation/validation_results.json").read_text())
compare_json("validation/candidates_table", table, cached_val["candidates_table"])
compare_json("validation/selection_trace", trace, cached_val["selection_trace"])
compare_json("validation/frozen_config_validation_summary",
             {n: {k: table[n][k] for k in cfg["validation_summary"][n]} for n in table}, cfg["validation_summary"])
compare_json("validation/cross_view_pooled", {k: int(sum(s[k] for s in scores.values())) for k in POOLED_KEYS},
             cached_val["cross_view_pooled"])
compare_files("validation/csv_files", vout, ROOT / "outputs/validation", CSV_PATTERNS)
report["runtime_s"] = {"validation": round(time.time() - t, 1)}

# ---------------------------------------------------------------- 3. synthetic test + experimental
cached_final = json.loads((ROOT / "outputs/final_results.json").read_text())
METHODS = cand + ["raw"]
for ds, data, n_img in (("synthetic_test", data30, 252), ("experimental", ROOT / "data/prepared/experimental", 10)):
    t = time.time()
    dout = OUT / ds
    rows, views, matches, scores, outputs, det = prepare(data, "test", dout)
    assert len(rows) == n_img
    meta = {r["image_id"]: r for r in rows}
    off_g = {k: s["official_gaussian"] for k, s in scores.items()}
    off_r = {k: s["official_raw"] for k, s in scores.items()}
    table, per_image = {}, {}
    for m in METHODS:
        table[m], per_image[m] = pl.score_method(data, "test", rows, outputs[m], off_r if m == "raw" else off_g, dout / "methods" / m)
        if ds == "synthetic_test":
            table[m]["grouped_bootstrap_ci"] = rel.pooled_grouped_ci(per_image[m])
    final_per = per_image[FROZEN]
    relres = reliability_block(data, "test", rows, outputs[FROZEN], final_per, scores, rel.SCORES, dout,
                               official_from_eval=True, tiebreak_fine=True, n_tb=1000)
    relres["random"] = {"official_curve": rel.random_ranking_curve(final_per),
                        "fine_curve": rel.random_ranking_curve(final_per, n=1000, fractions=rel.FINE_FRACTIONS)}
    strat = {m: {"by_noise": strata(per_image[m], meta, "noise_level"),
                 "by_scene": strata(per_image[m], meta, "group_id")} for m in ("raw", "gaussian_only", "union")}
    within = {}
    if ds == "synthetic_test":
        for lv in sorted({r["noise_level"] for r in rows}):
            sub = [x for x in final_per if meta[x["image_id"]]["noise_level"] == lv]
            within[lv] = {s: {"rho_f1": rel._spearman([scores[x["image_id"]][s] for x in sub], [x["f1"] for x in sub]),
                              "rho_error": rel._spearman([scores[x["image_id"]][s] for x in sub if x["mean_error_px"] is not None],
                                                         [x["mean_error_px"] for x in sub if x["mean_error_px"] is not None])}
                          for s in ("official_gaussian", "combined", "agreement")}
    c = cached_final[ds]
    compare_json(f"{ds}/methods_table", table, c["methods_table"])
    compare_json(f"{ds}/reliability", relres, c["reliability"])
    compare_json(f"{ds}/strata", strat, c["strata"])
    compare_json(f"{ds}/within_noise_spearman", within, c["within_noise_spearman"])
    compare_json(f"{ds}/cross_view_pooled", {k: int(sum(s[k] for s in scores.values())) for k in POOLED_KEYS},
                 c["cross_view_pooled"])
    compare_files(f"{ds}/csv_files", dout, ROOT / "outputs" / ds, CSV_PATTERNS)
    pl.dump(dout / "recomputed_results.json", {"methods_table": table, "reliability": relres, "strata": strat,
                                               "within_noise_spearman": within})
    report["runtime_s"][ds] = round(time.time() - t, 1)

# ---------------------------------------------------------------- 4. optional replication
if args.include_replication:
    t = time.time()
    assert sha(ROOT / "config/replication_protocol.json") == (ROOT / "config/replication_protocol.sha256").read_text().split()[0]
    data = ROOT / "data/prepared/ladder-replication"
    rout = OUT / "replication"
    rows, views, matches, scores, outputs, det = prepare(data, "replication", rout)
    assert len(rows) == 5640 and len({r["group_id"] for r in rows}) == 470
    meta = {r["image_id"]: r for r in rows}
    for s in scores.values():
        s["raw_count"] = -float(s["n_raw"])
    off_g = {k: s["official_gaussian"] for k, s in scores.items()}
    off_r = {k: s["official_raw"] for k, s in scores.items()}
    table, per_image = {}, {}
    for m in ("gaussian_only", "raw", "union"):
        table[m], per_image[m] = pl.score_method(data, "replication", rows, outputs[m], off_r if m == "raw" else off_g, rout / "methods" / m)
        table[m]["grouped_bootstrap_ci"] = rel.pooled_grouped_ci(per_image[m])
    SC = rel.SCORES + ["raw_count"]
    final_per = per_image[FROZEN]
    relres = reliability_block(data, "replication", rows, outputs[FROZEN], final_per, scores, SC, rout,
                               official_from_eval=False, tiebreak_fine=False, n_tb=200)
    relres["random"] = {"official_curve": rel.random_ranking_curve(final_per),
                        "fine_curve": rel.random_ranking_curve(final_per, n=200, fractions=rel.FINE_FRACTIONS)}
    by_noise = defaultdict(list)
    for r in final_per:
        by_noise[meta[r["image_id"]]["noise_level"]].append(r)
    within = {lv: {s: {"rho_f1": rel._spearman([scores[x["image_id"]][s] for x in rr], [x["f1"] for x in rr]),
                       "rho_error": rel._spearman([scores[x["image_id"]][s] for x in rr if x["mean_error_px"] is not None],
                                                  [x["mean_error_px"] for x in rr if x["mean_error_px"] is not None])}
                   for s in SC} for lv, rr in sorted(by_noise.items())}
    c = json.loads((ROOT / "outputs/replication/replication_results.json").read_text())
    compare_json("replication/methods_table", table, c["methods_table"])
    compare_json("replication/reliability", relres, c["reliability"])
    compare_json("replication/within_noise_spearman", within, c["within_noise_spearman"])
    compare_json("replication/cross_view_pooled", {k: int(sum(s[k] for s in scores.values())) for k in POOLED_KEYS},
                 c["cross_view_pooled"])
    compare_files("replication/csv_files", rout, ROOT / "outputs/replication",
                  ["view_predictions.csv", "methods/*/predictions.csv", "methods/*/official_eval/*.csv", "final/*/predictions.csv"])
    report["runtime_s"]["replication"] = round(time.time() - t, 1)

# ---------------------------------------------------------------- 5. verdict
comp = report["comparisons"]
report["all_comparisons_identical"] = all(v.get("identical", v.get("all_identical")) for v in comp.values())
report["verdict"] = "PASS" if (report["all_comparisons_identical"]
                               and report["checks"]["validation_reselects_frozen_method"]) else "FAIL"
report["runtime_s"]["total"] = round(time.time() - T0, 1)
report["replication_included"] = bool(args.include_replication)
pl.dump(OUT / "reproduction_report.json", report)
print(json.dumps({"verdict": report["verdict"], "reselected": selected, "runtime_s": report["runtime_s"],
                  "comparisons": {k: v.get("identical", v.get("all_identical")) for k, v in comp.items()}}, indent=2))
sys.exit(0 if report["verdict"] == "PASS" else 1)
