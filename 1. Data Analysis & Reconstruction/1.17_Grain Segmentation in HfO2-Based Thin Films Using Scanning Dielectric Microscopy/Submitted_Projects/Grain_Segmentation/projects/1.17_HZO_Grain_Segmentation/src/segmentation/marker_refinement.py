"""Marker spacing and local weak-boundary refinement utilities."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import label
from skimage.morphology import h_minima
from skimage.segmentation import watershed

from .boundary_core import _normalized_gradient


def gradient_relief(image: np.ndarray, sigma: float) -> np.ndarray:
    """Return the normalized fine-scale Sobel relief used by boundary_core."""
    array = np.asarray(image)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("image must be a nonempty 2D array")
    if not np.all(np.isfinite(array)):
        raise ValueError("image values must be finite")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    values = array.astype(np.float64, copy=False)
    lo, hi = float(np.min(values)), float(np.max(values))
    normalized = (values - lo) / (hi - lo) if hi > lo else np.zeros_like(values)
    return _normalized_gradient(normalized, float(sigma))


def _markers(relief: np.ndarray, depth: float) -> np.ndarray:
    result = label(h_minima(relief, depth), connectivity=1).astype(np.int32, copy=False)
    if result.max() == 0:
        result.flat[int(np.argmin(relief))] = 1
    return result


def watershed_with_markers(
    relief: np.ndarray, *, depth: float, min_distance: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Watershed all pixels from minima; optionally space marker representatives.

    Positive ``min_distance`` constrains Euclidean distance between selected
    representative pixels, not the distance between marker region edges.
    Representatives minimize relief within each 4-connected marker, with
    raster order breaking ties. Kept regions retain their original label order.
    """
    field = np.asarray(relief, dtype=np.float64)
    if field.ndim != 2 or field.size == 0 or not np.all(np.isfinite(field)):
        raise ValueError("relief must be a nonempty finite 2D array")
    if not np.isfinite(depth) or not 0 < depth <= 1:
        raise ValueError("depth must be finite and in (0, 1]")
    if not np.isfinite(min_distance) or min_distance < 0:
        raise ValueError("min_distance must be finite and nonnegative")
    markers = _markers(field, float(depth))
    positions = np.flatnonzero(markers.ravel())
    ids = markers.ravel()[positions]
    key_order = np.lexsort((positions, field.ravel()[positions], ids))
    _, first = np.unique(ids[key_order], return_index=True)
    representatives = positions[key_order[first]]
    raw_points = np.column_stack(np.unravel_index(representatives, markers.shape))

    if min_distance == 0:
        keep = np.ones(len(raw_points), dtype=bool)
    else:
        ranked = np.lexsort((representatives, field.ravel()[representatives]))
        tree = cKDTree(raw_points)
        keep = np.zeros(len(raw_points), dtype=bool)
        blocked = np.zeros(len(raw_points), dtype=bool)
        for index in ranked:
            if blocked[index]:
                continue
            keep[index] = True
            neighbors = np.asarray(tree.query_ball_point(raw_points[index], min_distance), dtype=np.intp)
            delta = raw_points[neighbors] - raw_points[index]
            blocked[neighbors[np.hypot(delta[:, 0], delta[:, 1]) < min_distance]] = True
    kept_ids = np.flatnonzero(keep) + 1
    retained_points = raw_points[keep]

    if not np.any(field):
        partition = np.ones(field.shape, dtype=np.int32)
    else:
        selected = np.isin(markers, kept_ids)
        selected_markers = np.where(selected, markers, 0)
        partition = watershed(field, markers=selected_markers, connectivity=ndi.generate_binary_structure(2, 1)).astype(np.int32)
    return partition, retained_points, raw_points


def shared_boundary_scores(labels: np.ndarray, relief: np.ndarray) -> list[dict]:
    """Measure contiguous-pixel contacts for each neighboring label pair."""
    regions = np.asarray(labels)
    field = np.asarray(relief, dtype=np.float64)
    if regions.ndim != 2 or regions.size == 0 or field.shape != regions.shape:
        raise ValueError("labels and relief must be equally shaped nonempty 2D arrays")
    if not np.all(np.isfinite(regions)) or np.any(regions < 1) or not np.all(regions == np.floor(regions)):
        raise ValueError("labels must be finite positive integers")
    if not np.all(np.isfinite(field)):
        raise ValueError("relief values must be finite")
    max_label = int(regions.max())
    pairs = []
    costs = []
    for a, b, cost in (
        (regions[:, :-1], regions[:, 1:], (field[:, :-1], field[:, 1:])),
        (regions[:-1, :], regions[1:, :], (field[:-1, :], field[1:, :])),
    ):
        mask = a != b
        if not np.any(mask):
            continue
        lo = np.minimum(a[mask].astype(np.int64), b[mask].astype(np.int64))
        hi = np.maximum(a[mask].astype(np.int64), b[mask].astype(np.int64))
        pairs.append(lo * (max_label + 1) + hi)
        # Average gradient at the two pixels that form each shared contact.
        costs.append((cost[0][mask] + cost[1][mask]) / 2)
    if not pairs:
        return []
    keys, inverse = np.unique(np.concatenate(pairs), return_inverse=True)
    all_costs = np.concatenate(costs)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=all_costs)
    scores = []
    for idx, key in enumerate(keys):
        count = int(counts[idx])
        mean = float(sums[idx] / count)
        first, second = divmod(int(key), max_label + 1)
        scores.append({"first_label": first, "second_label": second, "mean_edge": mean, "contacts": count})
    return scores


def merge_weak_boundaries(
    labels: np.ndarray, relief: np.ndarray, *, threshold: float, min_contacts: int = 3
) -> tuple[np.ndarray, list[dict]]:
    """Greedily merge disjoint label pairs with weak shared boundaries."""
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    if isinstance(min_contacts, bool) or int(min_contacts) != min_contacts or min_contacts < 1:
        raise ValueError("min_contacts must be a positive integer")
    candidates = [
        row for row in shared_boundary_scores(labels, relief)
        if row["mean_edge"] < threshold and row["contacts"] >= min_contacts
    ]
    candidates.sort(key=lambda row: (row["mean_edge"], row["first_label"], row["second_label"]))
    merged = labels.astype(np.int64, copy=True)
    used, accepted = set(), []
    for candidate in candidates:
        first, second = candidate["first_label"], candidate["second_label"]
        if first not in used and second not in used:
            merged[merged == second] = first
            used.update((first, second))
            accepted.append(candidate)
    return _contiguous(merged), accepted


def _contiguous(labels: np.ndarray) -> np.ndarray:
    _, inverse = np.unique(labels, return_inverse=True)
    return (inverse.reshape(labels.shape) + 1).astype(np.int32)
