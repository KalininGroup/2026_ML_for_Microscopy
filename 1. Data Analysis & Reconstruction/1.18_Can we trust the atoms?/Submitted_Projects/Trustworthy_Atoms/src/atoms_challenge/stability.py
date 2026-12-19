"""Select a denoising readout on validation groups and score held-out images."""

import argparse
import json
from pathlib import Path

import numpy as np

from .baseline import predict
from .data import read_manifest, read_sample
from .metrics import localization_metrics, match_coordinates, pooled
from .run import evaluate, write_csv


def plot_failure(out, image, reference, points, support, image_id, f1):
    from matplotlib import pyplot as plt

    pairs, _ = match_coordinates(points, reference)
    missed = np.ones(len(reference), dtype=bool)
    extra = np.ones(len(points), dtype=bool)
    missed[pairs[:, 1]] = False
    extra[pairs[:, 0]] = False
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")
    for ax in axes:
        ax.set_axis_off()
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Raw STEM and reference")
    axes[0].scatter(*reference.T, facecolors="none", edgecolors="lime", s=22)
    axes[1].imshow(predict(image, sigma=1.0)["processed"], cmap="gray")
    axes[1].set_title("Gaussian view and refined positions")
    dots = axes[1].scatter(*points.T, c=support, vmin=0, vmax=1, cmap="cool", s=12)
    axes[1].scatter(*reference[missed].T, marker="x", c="orange", s=32, label="Missed")
    axes[1].scatter(
        *points[extra].T, facecolors="none", edgecolors="red", s=32, label="Extra"
    )
    axes[1].legend(loc="lower right", fontsize=8)
    fig.colorbar(dots, ax=axes[1], label="Raw–Gaussian agreement")
    fig.suptitle(f"{image_id}  ·  F1 {f1:.3f}")
    fig.savefig(out / "worst_refined_image.png", dpi=160)
    plt.close(fig)

# Small, fixed grid. Keep detector spacing, scoring radius and threshold fixed
# across the raw and Gaussian control runs in the official baseline.
CANDIDATES = [
    (sigma, threshold)
    for sigma in (0.5, 1.0, 1.5)
    for threshold in (0.25, 0.35, 0.45)
]


def choose_readout(dataset):
    rows = read_manifest(dataset, "validation")
    test_groups = {row["group_id"] for row in read_manifest(dataset, "test")}
    if test_groups & {row["group_id"] for row in rows}:
        raise ValueError("Validation and test must contain disjoint scene groups.")
    samples = [read_sample(dataset, row) for row in rows]
    results = []
    for sigma, threshold in CANDIDATES:
        metrics = [
            localization_metrics(predict(image, sigma, threshold=threshold)["xy"], truth)
            for image, truth in samples
        ]
        results.append({"sigma": sigma, "threshold": threshold, **pooled(metrics)})
    results.sort(
        key=lambda row: (
            -row["f1"],
            row["mean_error_px"] if row["mean_error_px"] is not None else np.inf,
        )
    )
    return results


def stability_scores(image, result, sigma, threshold):
    """Measure how many predictions survive nearby smoothing strengths."""
    points = result["xy"]
    if not len(points):
        return np.empty(0), 0.0
    agreements = []
    for factor in (0.75, 1.25):
        other = predict(image, sigma * factor, threshold=threshold)["xy"]
        pairs, distances = match_coordinates(points, other, tolerance=2.0)
        support = np.zeros(len(points))
        support[pairs[:, 0]] = np.exp(-distances**2 / 2)
        union_size = len(points) + len(other) - len(pairs)
        agreements.append((support, support.sum() / union_size))
    scores = (agreements[0][0] + agreements[1][0]) / 2
    return scores, (agreements[0][1] + agreements[1][1]) / 2


def refine_raw(image):
    """Preserve raw seeds and use corroborated Gaussian positions for refinement."""
    return refine_detections(predict(image), predict(image, sigma=1.0))


def refine_detections(raw, smooth):
    pairs, shift = match_coordinates(raw["xy"], smooth["xy"], tolerance=1.0)
    raw_index, smooth_index = pairs.T
    refined = raw["xy"].copy()
    refined[raw_index] = smooth["xy"][smooth_index]
    # A refined position must not crowd another raw detection. Keep its raw
    # coordinate if the refinement would bring the two within two pixels.
    for index in raw_index:
        neighbors = np.linalg.norm(refined - refined[index], axis=1)
        neighbors[index] = np.inf
        if np.any(neighbors < 2.0):
            refined[index] = raw["xy"][index]
    support = np.zeros(len(refined))
    support[raw_index] = np.exp(-shift**2 / 2)
    image_confidence = float(support.mean()) if len(support) else 0.0
    return refined, support, image_confidence


def run(validation_data, test_data, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    candidates = choose_readout(validation_data)
    write_csv(out / "validation_grid.csv", candidates)
    chosen = candidates[0]
    sigma, threshold = chosen["sigma"], chosen["threshold"]
    rows = read_manifest(test_data, "test")
    validation_groups = {row["group_id"] for row in read_manifest(validation_data, "validation")}
    if validation_groups & {row["group_id"] for row in rows}:
        raise ValueError("Evaluation includes scene groups used for validation.")
    predictions = []
    failure = None
    for row in rows:
        image, reference = read_sample(test_data, row)
        result = predict(image, sigma, threshold=threshold)
        scores, image_score = stability_scores(image, result, sigma, threshold)
        refined, support, refined_score = refine_raw(image)
        f1 = localization_metrics(refined, reference)["f1"]
        if failure is None or f1 < failure[-1]:
            failure = (image, reference, refined, support, row["image_id"], f1)
        for method, points, point_scores, confidence in (
            ("tuned_prominence", result["xy"], result["confidence"], result["image_confidence"]),
            ("tuned_stability", result["xy"], scores, image_score),
            ("raw_refined", refined, support, refined_score),
        ):
            prefix = {"image_id": row["image_id"], "method": method}
            predictions.extend(
                [dict(prefix, x=x, y=y, confidence=score, image_confidence=confidence)
                 for (x, y), score in zip(points, point_scores)]
                or [dict(prefix, x="", y="", confidence="", image_confidence=confidence)]
            )
    prediction_path = out / "predictions.csv"
    write_csv(prediction_path, predictions)
    for method in ("tuned_prominence", "tuned_stability", "raw_refined"):
        evaluate(test_data, prediction_path, out / method, method=method)
    plot_failure(out, *failure)
    (out / "selection.json").write_text(json.dumps(chosen, indent=2) + "\n")
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-data", required=True)
    parser.add_argument("--test-data", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    print(json.dumps(run(args.validation_data, args.test_data, args.out), indent=2))


if __name__ == "__main__":
    main()
