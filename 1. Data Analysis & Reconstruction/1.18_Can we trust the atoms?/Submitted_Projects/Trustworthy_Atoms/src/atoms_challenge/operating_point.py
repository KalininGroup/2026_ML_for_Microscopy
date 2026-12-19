"""Fit a review threshold on validation scenes and audit it on locked test scenes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import beta

from .audit import infer_quality, load_quality_model
from .data import read_manifest, read_sample
from .metrics import localization_metrics
from .run import write_csv

THRESHOLDS = tuple(value / 100 for value in range(50, 100, 5))
MINIMUM_F1 = 0.8


def upper_failure_bound(failures, total, alpha):
    """One-sided exact binomial bound across exchangeable source scenes."""
    if not 0 <= failures <= total or total < 0 or not 0 < alpha < 1:
        raise ValueError("Invalid binomial counts or alpha.")
    if total == 0 or failures == total:
        return 1.0
    return float(beta.ppf(1 - alpha, failures + 1, total - failures))


def operating_counts(rows, threshold):
    """Count a scene as a failure if any of its accepted views fails."""
    if not rows:
        raise ValueError("Cannot evaluate an empty split.")
    groups = {row["group_id"] for row in rows}
    accepted = []
    if threshold is not None:
        accepted = [row for row in rows if row["score"] >= threshold]
    accepted_groups = {row["group_id"] for row in accepted}
    failed = [row for row in accepted if row["f1"] < MINIMUM_F1]
    failed_groups = {row["group_id"] for row in failed}
    return {
        "threshold": threshold,
        "views": len(rows),
        "accepted_views": len(accepted),
        "view_coverage": len(accepted) / len(rows),
        "failed_accepted_views": len(failed),
        "scenes": len(groups),
        "accepted_scenes": len(accepted_groups),
        "failed_accepted_scenes": len(failed_groups),
        "scene_failure_rate": len(failed_groups) / len(accepted_groups) if accepted_groups else None,
    }


def fit_threshold(validation, risk_budget=0.1, alpha=0.05):
    if not 0 < risk_budget < 1 or not 0 < alpha < 1:
        raise ValueError("Risk budget and alpha must be between zero and one.")
    results = []
    # The grid is fixed before scoring test scenes. Bound simultaneous searches.
    for threshold in THRESHOLDS:
        counts = operating_counts(validation, threshold)
        upper = upper_failure_bound(
            counts["failed_accepted_scenes"], counts["accepted_scenes"],
            alpha / len(THRESHOLDS),
        )
        results.append({
            **counts,
            "upper_scene_failure": upper,
            "eligible": counts["accepted_scenes"] > 0 and upper <= risk_budget,
        })
    # The ordered thresholds have nested acceptance sets.
    selected = next((row["threshold"] for row in results if row["eligible"]), None)
    return selected, results


def assess_threshold(validation, test, threshold, alpha=0.05):
    validation_groups = {row["group_id"] for row in validation}
    if validation_groups & {row["group_id"] for row in test}:
        raise ValueError("Validation and test contain overlapping source scenes.")
    counts = operating_counts(test, threshold)
    counts["upper_scene_failure"] = upper_failure_bound(
        counts["failed_accepted_scenes"], counts["accepted_scenes"], alpha
    )
    return counts


def needs_review(score, policy, *, cohort_id=None, model_sha256=None):
    """Apply a locked threshold only with caller-verified data and model provenance."""
    threshold = policy["threshold"]
    if (
        threshold is None
        or not cohort_id
        or not model_sha256
        or cohort_id != policy.get("cohort_id")
        or model_sha256 != policy.get("model_sha256")
    ):
        return True
    return not np.isfinite(score) or score < threshold


def score_split(dataset, model, split):
    rows = []
    for row in read_manifest(dataset, split):
        image, reference = read_sample(dataset, row)
        points, _, score = infer_quality(image, model, detector="gaussian")
        measured = localization_metrics(points, reference)
        rows.append({
            "image_id": row["image_id"], "group_id": row["group_id"],
            "score": score, "f1": measured["f1"],
        })
    return rows


def run(dataset, model_path, out, risk_budget=0.1, *, cohort_id=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model = load_quality_model(model_path)
    validation = score_split(dataset, model, "validation")
    threshold, candidates = fit_threshold(validation, risk_budget=risk_budget)
    write_csv(out / "validation_grid.csv", candidates)
    # Freeze and persist the choice before reading any test images.
    policy = {
        "threshold": threshold, "scene_risk_budget": risk_budget,
        "minimum_view_f1": MINIMUM_F1, "alpha": 0.05,
        "detector": "gaussian", "selection_split": "validation",
        "cohort_id": cohort_id,
        "model_sha256": hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
    }
    (out / "policy.json").write_text(json.dumps(policy, indent=2, allow_nan=False) + "\n")
    test = score_split(dataset, model, "test")
    result = assess_threshold(validation, test, threshold)
    write_csv(out / "test_operating_point.csv", [result])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--risk-budget", type=float, default=0.1)
    parser.add_argument("--cohort-id", help="Verified cohort identifier to bind to the review policy")
    args = parser.parse_args()
    print(json.dumps(run(args.data, args.model, args.out, args.risk_budget, cohort_id=args.cohort_id), indent=2))
