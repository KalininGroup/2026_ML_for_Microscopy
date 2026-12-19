"""Fit an image-level failure score for the fixed Wei detector."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.spatial import cKDTree

from .baseline import validated_image
from .data import read_manifest, read_sample
from .failure_audit import CANDIDATES, image_measurements
from .metrics import localization_metrics
from .run import write_csv
from .wei_grouped import family
from .wei_transfer import check_wei_metadata

THRESHOLDS = (.5, .6, .7, .75, .8, .85, .9, .95)
FEATURE_NAMES = (
    "log_pixel_scale", "gradient_energy", "gradient_directionality",
    "log_detection_density", "weak_peak_count_ratio", "strong_smoothing_count_ratio",
    "weak_peak_agreement", "strong_smoothing_agreement", "strict_peak_agreement",
)


def frame_features(image, pixel_nm):
    points, features = image_measurements(validated_image(image), pixel_nm)
    reference = points[0]
    agreements = []
    for variant in (points[1], points[3], points[4]):
        if not len(reference) or not len(variant):
            agreements.append(0.)
            continue
        forward = np.mean(cKDTree(variant).query(reference)[0] <= 2)
        backward = np.mean(cKDTree(reference).query(variant)[0] <= 2)
        agreements.append(float((forward + backward) / 2))
    return reference, np.r_[features, agreements]


def fit(rows):
    if not rows:
        raise ValueError("No development rows.")
    x = np.asarray([row["features"] for row in rows])
    y = np.asarray([row["f1"] >= .8 for row in rows], dtype=float)
    counts = Counter(row["group_id"] for row in rows)
    weights = np.array([row.get("group_weight", 1) / counts[row["group_id"]] for row in rows])
    mean = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - mean)**2, axis=0, weights=weights))
    scale[scale < 1e-10] = 1
    design = np.column_stack((np.ones(len(x)), (x - mean) / scale))

    def loss(beta):
        z = design @ beta
        loss = weights @ (np.logaddexp(0, z) - y * z) + 2 * (beta[1:] @ beta[1:])
        gradient = design.T @ (weights * (expit(z) - y))
        gradient[1:] += 4 * beta[1:]
        return loss, gradient

    if np.all(y == y[0]):
        raise ValueError("Require both failed and successful development views.")
    result = minimize(loss, np.zeros(design.shape[1]), method="L-BFGS-B", jac=True)
    if not result.success:
        raise RuntimeError(f"Confidence fit failed: {result.message}")
    return {"mean": mean.tolist(), "scale": scale.tolist(), "beta": result.x.tolist()}


def score(features, model):
    z = (np.asarray(features) - model["mean"]) / model["scale"]
    beta = np.asarray(model["beta"])
    return float(expit(beta[0] + z @ beta[1:]))


def held_out_scores(rows):
    result = {}
    for material in sorted({r["family"] for r in rows}):
        test = [r for r in rows if r["family"] == material]
        groups = {r["group_id"] for r in test}
        model = fit([r for r in rows if r["group_id"] not in groups])
        result.update({
            r["image_id"]: score(r["features"], model) if r["has_predictions"] else 0.
            for r in test
        })
    return result


def error_at_threshold(rows, threshold):
    accepted = [r for r in rows if threshold is not None and r["score"] >= threshold]
    failed = sum(r["f1"] < .8 for r in accepted)
    return {
        "threshold": threshold, "views": len(rows), "accepted": len(accepted),
        "failed_accepted": failed, "coverage": len(accepted) / len(rows),
        "failure_rate": failed / len(accepted) if accepted else None,
    }


def select_threshold(rows, failure_budget=.10):
    eligible = [
        row for threshold in THRESHOLDS
        if (row := error_at_threshold(rows, threshold))["accepted"] >= 15
        and row["failure_rate"] <= failure_budget
    ]
    return eligible[0]["threshold"] if eligible else None


def ranking_results(rows):
    ordered = sorted(rows, key=lambda row: (-row["score"], row["image_id"]))
    return [
        {"requested_coverage": coverage, "accepted": n,
         "failed_accepted": sum(row["f1"] < .8 for row in ordered[:n])}
        for coverage in (.5, .8, 1.) for n in [int(np.ceil(len(rows)*coverage))]
    ]


def run(dataset, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    materials = check_wei_metadata(dataset)["records"]
    rows = []
    for entry in read_manifest(dataset, "test"):
        image, truth = read_sample(dataset, entry)
        xy, features = frame_features(image, float(entry["pixel_size_nm"]))
        rows.append({
            "image_id": entry["image_id"], "group_id": entry["group_id"],
            "family": family(materials[entry["image_id"]]["material"]),
            "features": features, "has_predictions": bool(len(xy)),
            "f1": localization_metrics(xy, truth)["f1"],
        })
    scores = held_out_scores(rows)
    evaluated = [
        {key: value for key, value in row.items() if key != "features"} | {"score": scores[row["image_id"]]}
        for row in rows
    ]
    threshold = select_threshold(evaluated)
    artifact = {
        "model": fit(rows), "threshold": threshold,
        "research_comparison_threshold": threshold if threshold is not None else .75,
        "training_cohort": "Wei audited experimental snapshot",
        "target_minimum_f1": .8,
        "detector": list(CANDIDATES["previous"]),
        "threshold_selection": "Wei leave-family-out empirical failure budget, minimum 15 accepted",
    }
    (out / "frozen.json").write_text(json.dumps(artifact, indent=2, allow_nan=False) + "\n")
    write_csv(out / "wei_frames.csv", evaluated)
    write_csv(out / "wei_rank.csv", ranking_results(evaluated))
    write_csv(out / "wei_thresholds.csv", [error_at_threshold(evaluated, value) for value in THRESHOLDS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    run(args.data, args.out)
