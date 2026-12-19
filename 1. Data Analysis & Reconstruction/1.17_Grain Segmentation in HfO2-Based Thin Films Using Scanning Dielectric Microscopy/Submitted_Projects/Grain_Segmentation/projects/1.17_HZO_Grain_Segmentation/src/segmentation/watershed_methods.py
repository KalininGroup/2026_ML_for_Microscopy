"""Marker-controlled watershed candidates with explicit anti-oversegmentation controls."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import sobel, threshold_otsu
from skimage.measure import label
from skimage.morphology import remove_small_objects
from skimage.segmentation import relabel_sequential, watershed

from .threshold_methods import _image_01


def _remove_small_labels(labels: np.ndarray, min_area: int) -> np.ndarray:
    if min_area < 0:
        raise ValueError("min_area must be non-negative")
    if min_area == 0:
        return labels.astype(np.int32, copy=True)
    values, counts = np.unique(labels, return_counts=True)
    discard = values[(values != 0) & (counts < min_area)]
    result = labels.copy()
    if discard.size:
        result[np.isin(result, discard)] = 0
    result, _, _ = relabel_sequential(result.astype(np.int32, copy=False))
    return result.astype(np.int32, copy=False)


def marker_controlled_watershed(
    image: np.ndarray,
    *,
    smoothing_sigma: float = 1.0,
    foreground_threshold: str | float = "otsu",
    marker_min_distance: int = 7,
    min_area: int = 16,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create morphology candidates from a gradient watershed.

    Oversegmentation is controlled explicitly by a foreground mask,
    marker-minimum separation, and post-watershed minimum-area removal. Labels
    are candidate regions only, not physical grains.
    """
    if smoothing_sigma < 0:
        raise ValueError("smoothing_sigma must be non-negative")
    if marker_min_distance < 1:
        raise ValueError("marker_min_distance must be positive")
    scaled = _image_01(image)
    smooth = ndi.gaussian_filter(scaled, sigma=smoothing_sigma) if smoothing_sigma else scaled.copy()
    if foreground_threshold == "otsu":
        threshold_value = float(threshold_otsu(smooth)) if np.ptp(smooth) else 1.0
    else:
        threshold_value = float(foreground_threshold)
        if not 0 <= threshold_value <= 1:
            raise ValueError("Numeric foreground_threshold must be in [0, 1]")
    foreground = remove_small_objects(smooth > threshold_value, max_size=max(0, min_area - 1))
    distance = ndi.distance_transform_edt(foreground)
    coordinates = peak_local_max(
        distance,
        labels=foreground,
        min_distance=marker_min_distance,
        exclude_border=False,
    )
    markers = np.zeros_like(scaled, dtype=np.int32)
    if coordinates.size:
        markers[tuple(coordinates.T)] = np.arange(1, len(coordinates) + 1)
    markers = label(markers > 0, connectivity=1)
    if markers.max() == 0:
        labels = np.zeros_like(markers, dtype=np.int32)
    else:
        labels = watershed(sobel(smooth), markers=markers, mask=foreground).astype(np.int32)
    labels = _remove_small_labels(labels, min_area)
    return labels, {
        "method": "watershed",
        "smoothing_sigma": float(smoothing_sigma),
        "foreground_threshold": foreground_threshold,
        "foreground_threshold_value": threshold_value,
        "marker_min_distance": int(marker_min_distance),
        "min_area": int(min_area),
        "foreground_fraction": float(np.mean(foreground)),
        "marker_count": int(markers.max()),
        "region_count": int(labels.max()),
    }
