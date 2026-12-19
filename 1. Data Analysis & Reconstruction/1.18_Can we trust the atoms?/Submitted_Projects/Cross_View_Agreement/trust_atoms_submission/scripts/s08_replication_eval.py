"""Held-out synthetic replication (scenes 30..499) of the FROZEN method, per
config/replication_protocol.json. Verifies frozen-config, method-code and protocol hashes.
Outputs: outputs/replication/ (separate from the original 30-scene benchmark).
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
from trust_atoms import core, pipeline as pl, posthoc as ph, reliability as rel  # noqa: E402
from atoms_challenge.data import read_sample  # noqa: E402
from atoms_challenge.metrics import pooled  # noqa: E402

T0 = time.time()
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(ROOT / "config/frozen_config.json") == (ROOT / "config/frozen_config.sha256").read_text().split()[0]
assert sha(ROOT / "config/replication_protocol.json") == (ROOT / "config/replication_protocol.sha256").read_text().split()[0]
cfg = json.loads((ROOT / "config/frozen_config.json").read_text())
for p, h in cfg["method_code_sha256"].items():
    assert sha(ROOT / p) == h, f"method code changed: {p}"
FINAL = cfg["selected_method"]["name"]
assert FINAL == "gaussian_only"
DATA, OUT, SPLIT = ROOT / "data/prepared/ladder-replication", ROOT / "outputs/replication", "replication"

rows, views, det = pl.detect_split(DATA, SPLIT, OUT / "view_predictions.csv")
assert len(rows) == 5640 and len({r["group_id"] for r in rows}) == 470
meta = {r["image_id"]: r for r in rows}
matches = pl.all_matches(views)
scores = pl.all_scores(views, matches)
for k, s in scores.items():
    s["raw_count"] = -float(s["n_raw"])  # post hoc; direction fixed in protocol before evaluation
outputs = pl.method_outputs(views, matches)
off_g = {k: s["official_gaussian"] for k, s in scores.items()}
off_r = {k: s["official_raw"] for k, s in scores.items()}
print(f"detection done {time.time() - T0:.0f}s", flush=True)

table, per_image = {}, {}
for m in ("gaussian_only", "raw", "union"):
    table[m], per_image[m] = pl.score_method(DATA, SPLIT, rows, outputs[m], off_r if m == "raw" else off_g, OUT / "methods" / m)
    table[m]["grouped_bootstrap_ci"] = rel.pooled_grouped_ci(per_image[m])
print(f"methods scored {time.time() - T0:.0f}s", flush=True)

SCORES = rel.SCORES + ["raw_count"]
final_per = per_image[FINAL]
relres = {}
for s in SCORES:
    smap = {k: scores[k][s] for k in scores}
    pl.write_predictions(OUT / "final" / s / "predictions.csv", rows, outputs[FINAL], smap)
    relres[s] = {"official_curve": rel.curve_with_scores(final_per, smap),
                 "fine_curve": rel.curve_with_scores(final_per, smap, rel.FINE_FRACTIONS),
                 "ties": rel.tie_stats(smap),
                 "tiebreak_random_official": rel.random_tiebreak_curve(final_per, smap, n=200),
                 "spearman_f1": rel.spearman_grouped(final_per, smap, "f1"),
                 "spearman_mean_error": rel.spearman_grouped(final_per, smap, "mean_error_px")}
relres["random"] = {"official_curve": rel.random_ranking_curve(final_per),
                    "fine_curve": rel.random_ranking_curve(final_per, n=200, fractions=rel.FINE_FRACTIONS)}
print(f"reliability done {time.time() - T0:.0f}s", flush=True)

# per-noise metrics, within-noise Spearman (470 scenes per level), per-scene variation
by_noise = defaultdict(list)
for r in final_per:
    by_noise[meta[r["image_id"]]["noise_level"]].append(r)
noise_tab, within = {}, {}
for lv, rr in sorted(by_noise.items()):
    ids = {r["image_id"] for r in rr}
    noise_tab[lv] = {m: {**pooled([x for x in per_image[m] if x["image_id"] in ids]),
                         "n_failures": sum(x["f1"] < rel.MIN_F1 for x in per_image[m] if x["image_id"] in ids)}
                     for m in ("raw", "gaussian_only", "union")}
    noise_tab[lv]["mean_scores"] = {s: float(np.mean([scores[k][s] for k in ids])) for s in SCORES}
    within[lv] = {s: {"rho_f1": rel._spearman([scores[x["image_id"]][s] for x in rr], [x["f1"] for x in rr]),
                      "rho_error": rel._spearman([scores[x["image_id"]][s] for x in rr if x["mean_error_px"] is not None],
                                                 [x["mean_error_px"] for x in rr if x["mean_error_px"] is not None])}
                  for s in SCORES}
by_scene = defaultdict(list)
for r in final_per:
    by_scene[r["group_id"]].append(r)
scene_f1 = [pooled(v)["f1"] for v in by_scene.values()]
scene_err = [pooled(v)["mean_error_px"] for v in by_scene.values()]

# failures, saturation (official noise estimate) and column-level discrimination
acc = {v: defaultdict(list) for v in ("raw", "gaussian")}
noise_info = {}
for r in rows:
    img, truth = read_sample(DATA, r)
    noise_info[r["image_id"]] = ph.official_noise(img)
    ca = ph.column_arrays(views[r["image_id"]], matches[r["image_id"]], truth)
    for v in ca:
        for key, arr in ca[v].items():
            acc[v][key].append(arr)
acc = {v: {k: np.concatenate(a) for k, a in d.items()} for v, d in acc.items()}
col = ph.column_summary(acc)
rank = {s: {k: i + 1 for i, k in enumerate(sorted(scores, key=lambda k: (-scores[k][s], k)))} for s in SCORES}
failures = [{"image_id": x["image_id"], "noise_level": meta[x["image_id"]]["noise_level"], "f1": x["f1"],
             "official_noise": noise_info[x["image_id"]]["noise"],
             **{s: scores[x["image_id"]][s] for s in SCORES}, **{f"rank_{s}": rank[s][x["image_id"]] for s in SCORES}}
            for x in final_per if x["f1"] < rel.MIN_F1]
f1_of = {x["image_id"]: x["f1"] for x in final_per}
sat_ids = [k for k in scores if noise_info[k]["noise"] == 0.0 or scores[k]["official_gaussian"] >= 1 - 1e-6]
saturation = {"n_images_noise_eq_0": sum(v["noise"] == 0.0 for v in noise_info.values()),
              "n_images_official_gaussian_ge_1-1e-6": sum(s["official_gaussian"] >= 1 - 1e-6 for s in scores.values()),
              "n_saturated_union": len(sat_ids),
              "saturated_failures": sum(f1_of[k] < rel.MIN_F1 for k in sat_ids),
              "saturated_images": [{"image_id": k, "noise_level": meta[k]["noise_level"], "f1": f1_of[k],
                                    "official_gaussian": scores[k]["official_gaussian"], "agreement": scores[k]["agreement"],
                                    **noise_info[k]} for k in sorted(sat_ids)],
              "noise_estimate_quantiles": {q: float(np.percentile([v["noise"] for v in noise_info.values()], q)) for q in (0, 1, 5, 50)}}
core.write_csv(OUT / "per_image_final.csv",
               [{"image_id": x["image_id"], "group_id": x["group_id"], "noise_level": meta[x["image_id"]]["noise_level"],
                 **{f"final_{c}": x[c] for c in ("tp", "fp", "fn", "f1", "mean_error_px")}, "final_failure": x["f1"] < rel.MIN_F1,
                 **scores[x["image_id"]], **{f"img_{k}": v for k, v in noise_info[x["image_id"]].items()}} for x in final_per])
res = {"protocol_sha256": sha(ROOT / "config/replication_protocol.json"), "frozen_config_sha256": cfg and sha(ROOT / "config/frozen_config.json"),
       "n_images": len(rows), "n_scenes": 470, "detection": det, "methods_table": table, "reliability": relres,
       "per_noise": noise_tab, "within_noise_spearman": within,
       "scene_variation_final": {"f1_min": min(scene_f1), "f1_median": float(np.median(scene_f1)), "f1_max": max(scene_f1),
                                 "err_min": min(scene_err), "err_median": float(np.median(scene_err)), "err_max": max(scene_err),
                                 "n_scenes_with_failure": sum(any(x["f1"] < rel.MIN_F1 for x in v) for v in by_scene.values())},
       "failures": failures, "saturation": saturation, "column_level": col,
       "cross_view_pooled": {k: int(sum(s[k] for s in scores.values())) for k in ("n_raw", "n_gaussian", "n_matched", "n_raw_only", "n_gaussian_only")},
       "runtime_s": round(time.time() - T0, 1)}
pl.dump(OUT / "replication_results.json", res)
print(json.dumps({"runtime_s": res["runtime_s"], "n_failures": len(failures)}))
