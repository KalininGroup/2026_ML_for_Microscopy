"""Dependency-light robustness audit of unprocessed topography.

This deliberately is not persistent homology: no verified persistent-homology
library is installed in the project environment. It reports sensitivity of
upper-level excursion components and local maxima to explicit settings.
"""

from __future__ import annotations

import numpy as np
from skimage.feature import peak_local_max
from skimage.measure import label, regionprops

from .threshold_methods import _image_01


def topography_robustness_audit(
    image: np.ndarray,
    *,
    quantiles: list[float],
    peak_min_distances: list[int],
) -> list[dict[str, float | int | str]]:
    """Return reproducible, non-segmentation summaries of raw topography."""
    if not quantiles or any(not 0 < value < 1 for value in quantiles):
        raise ValueError("quantiles must be non-empty values strictly between 0 and 1")
    if not peak_min_distances or any(value < 1 for value in peak_min_distances):
        raise ValueError("peak_min_distances must contain positive integers")
    scaled = _image_01(image)
    rows: list[dict[str, float | int | str]] = []
    for quantile in quantiles:
        level = float(np.quantile(scaled, quantile))
        labels = label(scaled > level, connectivity=1)
        areas = np.asarray([region.area for region in regionprops(labels)], dtype=np.int64)
        rows.append({
            "audit_type": "upper_excursion_components",
            "quantile": float(quantile),
            "level": level,
            "min_peak_distance_pixels": 0,
            "component_count": int(labels.max()),
            "covered_fraction": float(np.mean(labels > 0)),
            "median_component_area_pixels": float(np.median(areas)) if areas.size else 0.0,
        })
    for distance in peak_min_distances:
        coordinates = peak_local_max(scaled, min_distance=distance, exclude_border=False)
        rows.append({
            "audit_type": "local_maxima_sensitivity",
            "quantile": 0.0,
            "level": 0.0,
            "min_peak_distance_pixels": int(distance),
            "component_count": int(len(coordinates)),
            "covered_fraction": 0.0,
            "median_component_area_pixels": 0.0,
        })
    return rows
