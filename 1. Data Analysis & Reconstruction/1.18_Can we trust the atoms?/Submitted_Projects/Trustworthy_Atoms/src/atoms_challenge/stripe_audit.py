"""Audit a gated line-offset correction using a frozen quality model."""

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .audit import image_candidates, infer_quality, load_quality_model, quality_matrix, risk_table, score_quality
from .baseline import validated_image
from .data import read_manifest, read_sample
from .metrics import localization_metrics, pooled
from .run import write_csv


def correct_line_offsets(image):
    """Estimate fast additive line offsets while preserving slow baseline trends."""
    image = validated_image(image)
    span = np.subtract(*np.percentile(image, [95, 5]))
    if span <= 0 or min(image.shape) < 24:
        return image, "none"
    rows = np.median(image, axis=1)
    cols = np.median(image, axis=0)
    rows -= gaussian_filter1d(rows, 2)
    cols -= gaussian_filter1d(cols, 2)
    strengths = np.array([rows.std(), cols.std()]) / span
    axis = int(np.argmax(strengths))
    # Chosen on the previous procedural benchmark. Keep this fixed on new scenes.
    if strengths[axis] <= 0.11 or strengths[axis] <= 1.5 * strengths[1 - axis]:
        return image, "none"
    if axis == 0:
        return image - rows[:, None], "rows"
    return image - cols[None, :], "columns"


def infer_with_correction(image, model, *, uncorrected=None):
    corrected, axis = correct_line_offsets(image)
    if axis == "none":
        xy, _, score = infer_quality(image, model) if uncorrected is None else uncorrected
        return xy, score, axis
    _, candidates, features = image_candidates(corrected)
    xy = candidates[0]
    score = float(score_quality(quality_matrix([features]), model)[0, 0]) if len(xy) else 0
    return xy, score, axis


def evaluate_correction(dataset, model_file, out, *, include_gaussian_ranked=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_quality_model(model_file)
    methods = {"adaptive": [], "stripe_aware": []}
    if include_gaussian_ranked:
        methods["gaussian_ranked"] = []
    predictions = []
    for row in read_manifest(dataset, "test"):
        image, truth = read_sample(dataset, row)
        original = infer_quality(image, model)
        old_xy, _, old_score = original
        xy, score, axis = infer_with_correction(image, model, uncorrected=original)
        original_metrics = localization_metrics(old_xy, truth)
        corrected_metrics = localization_metrics(xy, truth) if axis != "none" else original_metrics
        scores = [("adaptive", old_score, original_metrics), ("stripe_aware", score, corrected_metrics)]
        if include_gaussian_ranked:
            gaussian, _, rank = infer_quality(image, model, detector="gaussian")
            scores.append(("gaussian_ranked", rank, localization_metrics(gaussian, truth)))
        for method, confidence, metrics in scores:
            methods[method].append({
                "image_id": row["image_id"], "group_id": row["group_id"],
                "condition": row["noise_level"], "correction": axis if method == "stripe_aware" else "none",
                "agreement": confidence, "prominence": old_score,
                **metrics,
            })
            if method == "stripe_aware":
                prefix = {"image_id": row["image_id"], "image_confidence": confidence}
                predictions.extend(
                    [dict(prefix, x=x, y=y, confidence="") for x, y in xy]
                    or [dict(prefix, x="", y="", confidence="")]
                )
    write_csv(out / "predictions.csv", predictions)
    write_csv(out / "detection.csv", [
        {"method": method, "condition": condition, **pooled([
            row for row in rows if condition == "all" or row["condition"] == condition
        ])}
        for method, rows in methods.items()
        for condition in ["all", *sorted({row["condition"] for row in rows})]
    ])
    risk = []
    for method, rows in methods.items():
        for result in risk_table(rows):
            if result["ranking"] in ("agreement", "random"):
                floor = max(0, result["accepted"] - (len(rows) - result["total_failures"]))
                rank = "predicted_quality" if result["ranking"] == "agreement" else "random"
                risk.append({"method": method, **result, "ranking": rank, "best_possible_failures": floor})
    write_csv(out / "risk_coverage.csv", risk)
    write_csv(out / "frames.csv", [
        {"method": method, **row} for method, rows in methods.items() for row in rows
    ])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--include-gaussian-ranked", action="store_true")
    args = parser.parse_args()
    evaluate_correction(args.data, args.model, args.out, include_gaussian_ranked=args.include_gaussian_ranked)
