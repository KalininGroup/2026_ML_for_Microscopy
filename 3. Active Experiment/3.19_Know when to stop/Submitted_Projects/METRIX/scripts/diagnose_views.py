"""Evaluator-only diagnostics: how each view behaves per ROI under specimen-held-out models.

This script reads labels to explain errors for the team. It is NOT an acquisition policy
and its outputs must not be fed to a policy or used to tune on outer-test outcomes.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from reliable_sem.core import Dataset, ThresholdModel, iou, normalize


VIEWS = ("bse_low", "bse_high", "se_low", "se_high")


def predict_rows(dataset: Dataset, method: str):
    rows = []
    for held_out, train, test in dataset.folds():
        model = ThresholdModel(method).fit(train, dataset.image, dataset.label)
        for region in test:
            truth = dataset.label(region["roi"])
            truth_fraction = float(truth.mean())
            for view in VIEWS:
                image = dataset.image(region["roi"], view)
                pred = model.predict(image, view)
                error = (pred.fraction - truth_fraction) * 100.0
                rows.append(
                    {
                        "method": method,
                        "held_out_specimen": held_out,
                        "specimen": region["specimen"],
                        "roi": region["roi"],
                        "view": view,
                        "truth_fraction": truth_fraction,
                        "pred_fraction": pred.fraction,
                        "signed_error_pp": error,
                        "abs_error_pp": abs(error),
                        "iou": iou(pred.mask, truth),
                        "threshold": model.parameters[view][0],
                        "bright": model.parameters[view][1],
                        "stability": pred.features[0],
                        "noise": pred.features[1],
                        "contrast_std": pred.features[2],
                        "mean": float(np.asarray(image).mean()),
                        "std": float(np.asarray(image).std()),
                    }
                )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed")
    parser.add_argument("--output", default="results/diagnostics")
    args = parser.parse_args()

    dataset = Dataset(args.data)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    all_rows = []
    for method in ("fitted", "otsu"):
        rows = predict_rows(dataset, method)
        all_rows.extend(rows)
        with (out / f"roi_view_errors_{method}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    # Compact per-ROI table (fitted and Otsu signed/abs errors).
    rois = []
    seen = set()
    for row in all_rows:
        if row["roi"] not in seen:
            seen.add(row["roi"])
            rois.append((row["specimen"], row["roi"], row["truth_fraction"]))
    table = []
    for specimen, roi, truth in rois:
        item = {"specimen": specimen, "roi": roi, "truth_fraction": truth}
        for method in ("fitted", "otsu"):
            sel = [r for r in all_rows if r["roi"] == roi and r["method"] == method]
            for view in VIEWS:
                r = next(x for x in sel if x["view"] == view)
                item[f"{method}_{view}_pred"] = r["pred_fraction"]
                item[f"{method}_{view}_err_pp"] = r["signed_error_pp"]
                item[f"{method}_{view}_iou"] = r["iou"]
        table.append(item)
    with (out / "roi_compact.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    summary = {}
    for method in ("fitted", "otsu"):
        mrows = [r for r in all_rows if r["method"] == method]
        summary[method] = {}
        for view in VIEWS:
            v = [r for r in mrows if r["view"] == view]
            summary[method][view] = {
                "mae_pp": float(np.mean([r["abs_error_pp"] for r in v])),
                "median_abs_error_pp": float(np.median([r["abs_error_pp"] for r in v])),
                "bias_pp": float(np.mean([r["signed_error_pp"] for r in v])),
                "mean_iou": float(np.mean([r["iou"] for r in v])),
                "within_5pp": int(sum(r["abs_error_pp"] <= 5.0 for r in v)),
                "within_10pp": int(sum(r["abs_error_pp"] <= 10.0 for r in v)),
                "per_specimen_mae_pp": {
                    s: float(np.mean([r["abs_error_pp"] for r in v if r["specimen"] == s]))
                    for s in sorted({r["specimen"] for r in v})
                },
            }
        # Oracle diagnostics: for each ROI, which single view is closest.
        oracle = []
        for specimen, roi, truth in rois:
            item = {"roi": roi, "specimen": specimen}
            for view in VIEWS:
                r = next(x for x in mrows if x["roi"] == roi and x["view"] == view)
                item[view] = r["abs_error_pp"]
            best_view = min(VIEWS, key=lambda v: item[v])
            item["best_view"] = best_view
            item["best_error_pp"] = item[best_view]
            oracle.append(item)
        summary[method]["oracle_per_roi"] = oracle
        summary[method]["oracle_mean_best_pp"] = float(
            np.mean([o["best_error_pp"] for o in oracle])
        )
        summary[method]["oracle_within_5pp"] = int(
            sum(o["best_error_pp"] <= 5.0 for o in oracle)
        )

    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("=== per-view held-out error (12 ROIs) ===")
    for method in ("fitted", "otsu"):
        print(f"-- {method} --")
        for view in VIEWS:
            s = summary[method][view]
            print(
                f"{view:9s} MAE={s['mae_pp']:5.2f} bias={s['bias_pp']:+6.2f} "
                f"IoU={s['mean_iou']:.3f} <=5pp:{s['within_5pp']}/12 "
                f"per-spec={ {k: round(v,1) for k,v in s['per_specimen_mae_pp'].items()} }"
            )
        print(f"oracle single view mean best={summary[method]['oracle_mean_best_pp']:.2f} pp; <=5pp:{summary[method]['oracle_within_5pp']}/12")
        print("best view counts:", {v: sum(o["best_view"] == v for o in summary[method]["oracle_per_roi"]) for v in VIEWS})

    print("\n=== fitted signed error pp per ROI (truth fraction) ===")
    print(f"{'roi':38s} {'truth':>6s} {'bse_low':>8s} {'bse_high':>9s} {'se_low':>8s} {'se_high':>8s}")
    for specimen, roi, truth in rois:
        r = {x["view"]: x for x in all_rows if x["roi"] == roi and x["method"] == "fitted"}
        print(f"{roi:38s} {truth:6.3f} {r['bse_low']['signed_error_pp']:+8.1f} {r['bse_high']['signed_error_pp']:+9.1f} {r['se_low']['signed_error_pp']:+8.1f} {r['se_high']['signed_error_pp']:+8.1f}")


if __name__ == "__main__":
    main()
