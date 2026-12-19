"""POST-HOC diagnostic (uses references, analysis only): does the label-free scale estimate
match the reference nearest-neighbour spacing, and does mismatch explain Wei failures?"""

import argparse
import csv
import json

import numpy as np
from scipy.spatial import cKDTree

from trustatoms.data import ROOT, load_split
from trustatoms.scale import column_spacing_peaks, dominant_period

ap = argparse.ArgumentParser()
ap.add_argument("--estimator", default="period", choices=["period", "nn"])
args = ap.parse_args()
est = dominant_period if args.estimator == "period" else column_spacing_peaks
meth = "fused" if args.estimator == "period" else "fused-nn"
per = {r["image_id"]: r for r in csv.DictReader(open(ROOT / f"outputs/scores/wei-experimental-test/{meth}/per_image.csv"))}
rows = []
for r, im, ref in load_split("wei-experimental", "test"):
    nn = np.median(cKDTree(ref).query(ref, 2)[0][:, 1]) if len(ref) > 1 else np.nan
    p = est(im)
    rows.append({"image_id": r["image_id"], "period_px": p, "ref_nn_px": float(nn), "ratio": float(p / nn),
                 "f1": float(per[r["image_id"]]["f1"]), "precision": float(per[r["image_id"]]["precision"]),
                 "recall": float(per[r["image_id"]]["recall"])})
ratio = np.array([x["ratio"] for x in rows])
f1 = np.array([x["f1"] for x in rows])
ok = (ratio > 0.75) & (ratio < 1.35)
summary = {"n": len(rows), "n_scale_consistent": int(ok.sum()),
           "mean_f1_scale_consistent": float(f1[ok].mean()), "mean_f1_scale_inconsistent": float(f1[~ok].mean()),
           "frac_failures_explained": float(np.mean(~ok[f1 < 0.8])) if (f1 < 0.8).any() else None}
print(json.dumps(summary, indent=1))
for x in sorted(rows, key=lambda x: x["f1"])[:12]:
    print(f"{x['image_id']} f1 {x['f1']:.3f} P {x['precision']:.2f} R {x['recall']:.2f} period {x['period_px']:.1f} refNN {x['ref_nn_px']:.1f} ratio {x['ratio']:.2f}")
(ROOT / "outputs/scores/wei-experimental-test" / ("scale_diagnostic.json" if args.estimator == "period" else "scale_diagnostic_nn.json")).write_text(json.dumps({"summary": summary, "images": rows}, indent=1))
