"""POST-HOC descriptive analyses (Option B) on the ORIGINAL synthetic test and experimental
results. Uses cached outputs + NPZ references only; changes no method, no official result.
Output: outputs/posthoc/posthoc_results.json
"""
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from trust_atoms import core, pipeline as pl, posthoc as ph, reliability as rel  # noqa: E402
from atoms_challenge.data import read_manifest, read_sample  # noqa: E402
from atoms_challenge.metrics import localization_metrics, pooled  # noqa: E402

T0 = time.time()
DS = {"synthetic_test": (ROOT / "data/prepared/ladder-30", "test"),
      "experimental": (ROOT / "data/prepared/experimental", "test")}
SCORES = rel.SCORES + ["raw_count"]


def rows_csv(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def preds(p):
    out = defaultdict(list)
    for r in rows_csv(p):
        out[r["image_id"]]  # ensure key for blank rows
        if r["x"] != "":
            out[r["image_id"]].append([float(r["x"]), float(r["y"])])
    return {k: np.asarray(v, float).reshape(-1, 2) for k, v in out.items()}


res = {"label": "POST HOC (motivated after viewing frozen results); descriptive only", "roi_margin_px": ph.ROI_MARGIN_PX}
for ds, (data, split) in DS.items():
    D = {}
    O = ROOT / "outputs" / ds
    per = rel.read_per_image(O / "methods/gaussian_only/official_eval/per_image.csv")
    fin = {r["image_id"]: r for r in rows_csv(O / "per_image_final.csv")}
    smaps = {s: {k: float(fin[k][s]) for k in fin} for s in rel.SCORES}
    smaps["raw_count"] = {k: -float(fin[k]["n_raw"]) for k in fin}  # fewer raw detections = more reliable
    # 1) raw-count comparator next to the frozen scores (same final predictions)
    D["ranking"] = {s: {"official_curve": rel.curve_with_scores(per, m), "ties": rel.tie_stats(m),
                        "spearman_f1": rel.spearman_grouped(per, m, "f1"),
                        "spearman_mean_error": rel.spearman_grouped(per, m, "mean_error_px")} for s, m in smaps.items()}
    # 2) within-noise Spearman for all scores (synthetic only)
    if ds == "synthetic_test":
        lv = defaultdict(list)
        for r in per:
            lv[fin[r["image_id"]]["noise_level"]].append(r)
        D["within_noise_spearman"] = {
            l: {s: {"rho_f1": rel._spearman([smaps[s][x["image_id"]] for x in rr], [x["f1"] for x in rr]),
                    "rho_error": rel._spearman([smaps[s][x["image_id"]] for x in rr], [x["mean_error_px"] for x in rr])}
                for s in SCORES} for l, rr in sorted(lv.items())}
    # 3) column-level discrimination (from cached column_level.csv)
    cl = rows_csv(O / "column_level.csv")
    acc = {}
    for v in ("raw", "gaussian"):
        sub = [c for c in cl if c["view"] == v]
        acc[v] = {"is_tp": np.array([c["is_tp"] == "True" for c in sub]),
                  "matched": np.array([c["cross_view"] == "matched" for c in sub]),
                  "disp": np.array([float(c["displacement_px"]) if c["displacement_px"] else np.nan for c in sub]),
                  "err": np.array([float(c["gt_error_px"]) if c["gt_error_px"] else np.nan for c in sub])}
    D["column_level"] = ph.column_summary(acc)
    # 4) saturation mechanism + 5) symmetric-ROI border diagnostic
    mrows = read_manifest(data, split)
    noise = {}
    P = {m: preds(O / "methods" / m / "predictions.csv") for m in ("gaussian_only", "raw", "union")}
    roi_rows = {m: [] for m in P}
    refs_total = refs_kept = 0
    for r in mrows:
        img, truth = read_sample(data, r)
        noise[r["image_id"]] = ph.official_noise(img)
        t_roi = ph.roi(truth, img.shape)
        refs_total += len(truth); refs_kept += len(t_roi)
        for m in P:
            roi_rows[m].append(localization_metrics(ph.roi(P[m][r["image_id"]], img.shape), t_roi, 2.0))
    D["saturation"] = {"n_images": len(noise), "n_noise_eq_0": sum(v["noise"] == 0 for v in noise.values()),
                       "images_noise_eq_0": {k: {**v, "official_gaussian": float(fin[k]["official_gaussian"]),
                                                 "official_raw": float(fin[k]["official_raw"]),
                                                 "final_f1": float(fin[k]["final_f1"])}
                                             for k, v in noise.items() if v["noise"] == 0},
                       "noise_quantiles": {q: float(np.percentile([v["noise"] for v in noise.values()], q)) for q in (0, 1, 5, 50)},
                       "frac_residual_equal_median_quantiles": {q: float(np.percentile([v["frac_residual_equal_median"] for v in noise.values()], q)) for q in (50, 95, 100)}}
    D["border_roi_diagnostic"] = {"rule": f"keep predictions AND references with {ph.ROI_MARGIN_PX} <= x,y <= size-1-{ph.ROI_MARGIN_PX}; official matcher",
                                  "references_total": refs_total, "references_in_roi": refs_kept,
                                  "methods": {m: pooled(v) for m, v in roi_rows.items()},
                                  "n_failures_roi": {m: sum(x["f1"] < 0.8 for x in v) for m, v in roi_rows.items()}}
    res[ds] = D
res["runtime_s"] = round(time.time() - T0, 1)
pl.dump(ROOT / "outputs/posthoc/posthoc_results.json", res)
print(json.dumps({"runtime_s": res["runtime_s"]}))
