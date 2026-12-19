"""Diagnostics for candidate masks and labels, not ground-truth accuracy metrics."""

from __future__ import annotations

from typing import Any

import numpy as np
from skimage.measure import label, regionprops
from skimage.segmentation import find_boundaries, relabel_sequential


def labels_from_candidate(candidate: np.ndarray) -> np.ndarray:
    """Return labels while retaining an existing candidate partition.

    Binary masks are connected-component labelled. Integer watershed labels are
    relabelled consecutively without merging adjacent regions, which would erase
    the watershed partition and under-report its region count.
    """
    array = np.asarray(candidate)
    if array.ndim != 2:
        raise ValueError(f"Expected 2D candidate image, received {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Candidate image contains NaN or infinite values")
    positive_values = np.unique(array[array > 0])
    if positive_values.size <= 1:
        return label(array > 0, connectivity=1).astype(np.int32)
    labels, _, _ = relabel_sequential(array.astype(np.int32, copy=False))
    return labels.astype(np.int32, copy=False)


def _border_labels(labels: np.ndarray) -> set[int]:
    border = np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
    return {int(value) for value in np.unique(border) if value != 0}


def candidate_region_statistics(candidate: np.ndarray, *, very_small_area: int = 16) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Summarise candidate connected regions in pixel units only.

    Returned statistics describe image-processing regions. They make no claim
    that a component corresponds to a physical grain.
    """
    if very_small_area < 0:
        raise ValueError("very_small_area must be non-negative")
    labels = labels_from_candidate(candidate)
    properties = regionprops(labels)
    areas = np.asarray([region.area for region in properties], dtype=np.int64)
    border_ids = _border_labels(labels) if labels.max() else set()
    boundaries = find_boundaries(labels, mode="outer")
    count = int(len(areas))
    stats: dict[str, Any] = {
        "region_count": count,
        "foreground_fraction": float(np.mean(labels > 0)),
        "boundary_length_pixels": int(np.count_nonzero(boundaries)),
        "border_region_count": int(len(border_ids)),
        "border_region_fraction": float(len(border_ids) / count) if count else 0.0,
        "very_small_region_count": int(np.count_nonzero(areas < very_small_area)),
        "very_small_area_threshold_pixels": int(very_small_area),
        "area_mean_pixels": float(areas.mean()) if count else 0.0,
        "area_median_pixels": float(np.median(areas)) if count else 0.0,
        "area_std_pixels": float(areas.std()) if count else 0.0,
        "area_min_pixels": int(areas.min()) if count else 0,
        "area_max_pixels": int(areas.max()) if count else 0,
    }
    return stats, labels, areas


def mask_iou(first: np.ndarray, second: np.ndarray) -> float:
    """Binary-mask agreement; this is not IoU against a ground truth."""
    first_mask, second_mask = np.asarray(first, dtype=bool), np.asarray(second, dtype=bool)
    if first_mask.shape != second_mask.shape:
        raise ValueError("Masks must have the same shape")
    union = np.count_nonzero(first_mask | second_mask)
    return float(np.count_nonzero(first_mask & second_mask) / union) if union else 1.0


def boundary_overlap(first_labels: np.ndarray, second_labels: np.ndarray) -> float:
    """Symmetric boundary-pixel agreement between two candidate partitions."""
    if first_labels.shape != second_labels.shape:
        raise ValueError("Label arrays must have the same shape")
    first = find_boundaries(first_labels, mode="outer")
    second = find_boundaries(second_labels, mode="outer")
    union = np.count_nonzero(first | second)
    return float(np.count_nonzero(first & second) / union) if union else 1.0
