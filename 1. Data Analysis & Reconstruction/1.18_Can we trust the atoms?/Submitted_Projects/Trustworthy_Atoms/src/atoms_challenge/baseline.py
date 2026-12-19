"""A deliberately simple CPU baseline; confidence is an uncalibrated heuristic."""

import numpy as np
from scipy.ndimage import find_objects, gaussian_filter, label, maximum_filter, minimum_filter


def validated_image(image):
    image = np.asarray(image, dtype=float)
    if image.ndim != 2 or not image.size or not np.isfinite(image).all():
        raise ValueError("Expected a non-empty, finite 2D image")
    magnitude = np.max(np.abs(image))
    # Protect percentile interpolation and squared image gradients from overflow.
    return image / magnitude if magnitude > 1e100 else image


def predict(image, sigma=0.0, min_distance=4, threshold=0.25, *, candidate_radius=None):
    image = validated_image(image)
    if (
        not np.isfinite(sigma) or sigma < 0
        or not isinstance(min_distance, (int, np.integer)) or min_distance < 1
        or not 0 <= threshold <= 1
    ):
        raise ValueError("Finite sigma>=0, integer min_distance>=1 and 0<=threshold<=1 required")
    lo, hi = np.percentile(image, [1, 99])
    scaled = (image - lo) / max(hi - lo, 1e-12)
    processed = gaussian_filter(scaled, sigma) if sigma else scaled.copy()
    if candidate_radius is None:
        candidate_radius = min_distance
    if not isinstance(candidate_radius, (int, np.integer)) or not 1 <= candidate_radius <= min_distance:
        raise ValueError("Candidate radius must be an integer from one to min_distance.")
    size = 2 * candidate_radius + 1
    # Require positive local prominence: constant images must yield no columns.
    floor = minimum_filter(processed, size=size, mode="reflect")
    mask = (
        (processed == maximum_filter(processed, size=size, mode="reflect"))
        & (processed > threshold)
        & (processed - floor > 1e-8)
    )
    # Each equal-valued plateau produces at most one candidate.
    labels, _ = label(mask)
    candidates = []
    for k, bounds in enumerate(find_objects(labels), start=1):
        rows, cols = np.where(labels[bounds] == k)
        rows += bounds[0].start
        cols += bounds[1].start
        j = int(np.argmax(processed[rows, cols]))
        candidates.append((processed[rows[j], cols[j]], int(rows[j]), int(cols[j])))
    # Explicit nonmaximum suppression resolves equal-height peaks deterministically.
    kept = []
    buckets = {}
    for _, row, col in sorted(candidates, key=lambda x: (-x[0], x[1], x[2])):
        by, bx = row // min_distance, col // min_distance
        neighbors = (
            point
            for gy in range(by - 1, by + 2)
            for gx in range(bx - 1, bx + 2)
            for point in buckets.get((gy, gx), ())
        )
        if all((row - r) ** 2 + (col - c) ** 2 >= min_distance**2 for r, c in neighbors):
            kept.append((row, col))
            buckets.setdefault((by, bx), []).append((row, col))
    residual = scaled - gaussian_filter(scaled, 1)
    noise = np.median(np.abs(residual - np.median(residual))) / 0.6745
    points, confidences = [], []
    for row, col in kept:
        r0, r1 = max(0, row - 2), min(image.shape[0], row + 3)
        c0, c1 = max(0, col - 2), min(image.shape[1], col + 3)
        patch = processed[r0:r1, c0:c1]
        weights = np.maximum(patch - patch.min(), 0)
        total = weights.sum()
        yy, xx = np.mgrid[r0:r1, c0:c1]
        points.append(
            [float((weights * xx).sum() / total), float((weights * yy).sum() / total)]
            if total
            else [col, row]
        )
        prominence = max(float(processed[row, col] - floor[row, col]), 0)
        confidences.append(prominence / (prominence + 3 * noise + 1e-12))
    return {
        "xy": np.asarray(points, dtype=float).reshape(-1, 2),
        "confidence": np.asarray(confidences, dtype=float),
        "image_confidence": float(np.median(confidences)) if confidences else 0.0,
        "processed": processed,
    }
