"""Synthetic engineering harness only; not a microscopy challenge result."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--sweep", action="store_true")
args = parser.parse_args()
root = Path(__file__).resolve().parent
out = root / "results" / ("synthetic_sweep" if args.sweep else "synthetic_smoke")
out.mkdir(parents=True, exist_ok=True)
seed = 125
size = 96
radius = 5.0  # pixels; provisional engineering tolerance
threshold = 0.22  # fixed before evaluation; not fitted to test labels
rng = np.random.default_rng(seed)
y, x = np.mgrid[:size, :size]
truth = np.array([[24., 25.], [50., 68.], [73., 32.]])  # y,x
image = 0.15 + rng.normal(0, 0.025, (size, size))
for cy, cx in truth:
    image += 0.8 * np.exp(-((y-cy)**2 + (x-cx)**2) / 8)
coords = np.column_stack((y.ravel(), x.ravel()))
order = rng.permutation(size * size)
fractions = [0.1]
if args.sweep:
    fractions = [0.01, 0.025, 0.05, 0.1, 0.2]
rows = []
for fraction in fractions:
    budget = round(fraction * size * size)
    indices = order[:budget]
    measured_coords = coords[indices]
    measured_values = image.ravel()[indices].copy()
    mask_hash = hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest()
    np.savez(out / f"measurements_{fraction}.npz", coordinates_yx=measured_coords,
             values=measured_values, shape=image.shape, indices=indices)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(image, cmap="gray")
    axes[0].scatter(truth[:, 1], truth[:, 0], facecolors="none", edgecolors="lime")
    axes[0].set_title("SYNTHETIC reference + truth")
    for method, ax in zip(["direct_sparse", "nearest_reconstruction"], axes[1:]):
        start = perf_counter()
        tree = cKDTree(measured_coords)
        if method == "direct_sparse":
            # Features and candidate centers use measured pixels only. No image completion.
            neighbours = tree.query_ball_point(measured_coords, r=8)
            scores = np.zeros(budget)
            for i, nearby in enumerate(neighbours):
                scores[i] = measured_values[i] - np.median(measured_values[nearby])
            candidates = measured_coords
            display = np.full(image.shape, np.nan)
            display.ravel()[indices] = measured_values
        else:
            nearest = tree.query(coords)[1]
            reconstructed = measured_values[nearest].reshape(image.shape)
            # The measured values are preserved exactly by nearest interpolation.
            assert np.array_equal(reconstructed.ravel()[indices], measured_values)
            contrast = reconstructed - gaussian_filter(reconstructed, 4)
            peaks = (contrast == maximum_filter(contrast, size=5))
            candidates = coords[peaks.ravel()]
            scores = contrast[peaks]
            display = reconstructed
        ranked = np.argsort(-scores)
        selected = []
        for i in ranked:
            if scores[i] < threshold:
                break
            point = candidates[i]
            if not selected or np.min(np.linalg.norm(np.array(selected)-point, axis=1)) > 8:
                selected.append(point)
        predictions = np.array(selected).reshape(-1, 2)
        elapsed = perf_counter() - start
        errors = np.array([])
        if len(predictions):
            distances = np.linalg.norm(predictions[:, None] - truth[None, :], axis=2)
            cost = np.where(distances <= radius, distances, 1e6)
            pi, ti = linear_sum_assignment(cost)
            errors = distances[pi, ti][distances[pi, ti] <= radius]
        tp = len(errors)
        row = dict(dataset="SYNTHETIC_ONLY", method=method, fraction=fraction,
                   budget=budget, mask_sha256=mask_hash, tp=tp, fp=len(predictions)-tp,
                   fn=len(truth)-tp, precision=tp/len(predictions) if len(predictions) else 0,
                   recall=tp/len(truth), localization_error_px=float(errors.mean()) if tp else None,
                   runtime_seconds=elapsed)
        rows.append(row)
        np.save(out / f"predictions_{method}_{fraction}.npy", predictions)
        ax.imshow(display, cmap="gray")
        ax.scatter(truth[:, 1], truth[:, 0], facecolors="none", edgecolors="lime", label="truth")
        if len(predictions):
            ax.scatter(predictions[:, 1], predictions[:, 0], marker="x", color="red", label="prediction")
        ax.set_title(f"{method}\nP={row['precision']:.2f}, R={row['recall']:.2f}")
        assert tp + row["fn"] == len(truth)
    fig.suptitle(f"SYNTHETIC ONLY: identical {budget} measured pixels, seed {seed}")
    fig.tight_layout()
    fig.savefig(out / f"cases_{fraction}.png", dpi=140)
    plt.close(fig)
    assert rows[-1]["mask_sha256"] == rows[-2]["mask_sha256"]
with (out / "metrics.csv").open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
(out / "run.json").write_text(json.dumps(dict(seed=seed, threshold=threshold,
    tolerance_px=radius, fractions=fractions, status="SYNTHETIC_ONLY",
    numpy=np.__version__, timing="CPU inference including reconstruction and NMS; excludes scoring/IO"), indent=2))
print(json.dumps(rows, indent=2))
