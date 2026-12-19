"""Maximum-cardinality one-to-one matching with distance as a tie-breaker."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def sparse_match(predicted, reference, tolerance):
    """Use only admissible local edges and a private unmatched edge per prediction."""
    n, m = len(predicted), len(reference)
    nearby = cKDTree(predicted).sparse_distance_matrix(
        cKDTree(reference), tolerance, output_type="coo_matrix"
    )
    index = np.arange(n)
    # Sparse matching ignores explicit zeros. Adding one to every edge retains
    # exact-coordinate matches and adds the same constant to every solution.
    graph = coo_matrix((
        np.r_[1 + nearby.data / tolerance, np.full(n, n + 2.0)],
        (np.r_[nearby.row, index], np.r_[nearby.col, m + index]),
    ), shape=(n, m + n)).tocsr()
    pred, ref = min_weight_full_bipartite_matching(graph)
    valid = ref < m
    pred, ref = pred[valid], ref[valid]
    return np.column_stack((pred, ref)), np.linalg.norm(predicted[pred] - reference[ref], axis=1)


def _coordinates(points):
    points = np.asarray(points, dtype=float)
    if points.ndim == 1 and points.size % 2 == 0:
        return points.reshape(-1, 2)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Coordinates must have shape (N, 2)")
    return points


def match_coordinates(predicted, reference, tolerance=2.0):
    predicted, reference = _coordinates(predicted), _coordinates(reference)
    if not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Matching tolerance must be finite and positive")
    if not np.isfinite(predicted).all() or not np.isfinite(reference).all():
        raise ValueError("Coordinates must be finite")
    n, m = len(predicted), len(reference)
    if not n or not m:
        return np.empty((0, 2), int), np.empty(0, float)
    if n * (m + n) > 2_000_000:
        return sparse_match(predicted, reference, tolerance)
    distance = cdist(predicted, reference)
    # Each valid edge costs <=1. One lost match costs n+1, more than any
    # possible improvement in total distance: cardinality has priority.
    unmatched = n + 1.0
    cost = np.full((n, m + n), unmatched)
    cost[:, :m] = np.where(
        distance <= tolerance, distance / tolerance, unmatched * (n + 1)
    )
    pred, ref = linear_sum_assignment(cost)
    valid = ref < m
    pred, ref = pred[valid], ref[valid]
    valid = distance[pred, ref] <= tolerance
    pairs = np.column_stack([pred[valid], ref[valid]])
    return pairs, distance[pairs[:, 0], pairs[:, 1]]


def localization_metrics(predicted, reference, tolerance=2.0, pixel_size_nm=None):
    predicted, reference = _coordinates(predicted), _coordinates(reference)
    pairs, errors = match_coordinates(predicted, reference, tolerance)
    tp, fp, fn = len(pairs), len(predicted) - len(pairs), len(reference) - len(pairs)
    precision = tp / (tp + fp) if tp + fp else (1.0 if not fn else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
    if pixel_size_nm is not None and (
        not np.isfinite(pixel_size_nm) or pixel_size_nm <= 0
    ):
        raise ValueError("pixel_size_nm must be positive and finite")
    mean = float(errors.mean()) if len(errors) else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_error_px": mean,
        "median_error_px": float(np.median(errors)) if len(errors) else None,
        "mean_error_nm": mean * pixel_size_nm
        if mean is not None and pixel_size_nm is not None
        else None,
        "matched_distance_sum_px": float(errors.sum()),
    }


def pooled(rows):
    tp, fp, fn = (sum(r[key] for r in rows) for key in ["tp", "fp", "fn"])
    return {
        "n_images": len(rows),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else (1.0 if not fn else 0.0),
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0,
        "mean_error_px": sum(r["matched_distance_sum_px"] for r in rows) / tp
        if tp
        else None,
    }


def selective_curve(rows, fractions=(0.25, 0.5, 0.75, 1.0), minimum_f1=0.8):
    if not rows:
        raise ValueError("Cannot score zero images")
    ordered = sorted(rows, key=lambda r: (-r["image_confidence"], r["image_id"]))
    curve = []
    for fraction in fractions:
        if not 0 < fraction <= 1:
            raise ValueError("Coverage fractions must be in (0,1]")
        n = max(1, int(np.ceil(len(rows) * fraction)))
        accepted = ordered[:n]
        failures = sum(r["f1"] < minimum_f1 for r in accepted)
        curve.append(
            {
                "requested_coverage": fraction,
                "coverage": n / len(rows),
                "accepted_images": n,
                "total_images": len(rows),
                "accepted_failure_rate": failures / n,
                "reliable_yield": (n - failures) / len(rows),
                "minimum_f1": minimum_f1,
                **pooled(accepted),
            }
        )
    return curve
