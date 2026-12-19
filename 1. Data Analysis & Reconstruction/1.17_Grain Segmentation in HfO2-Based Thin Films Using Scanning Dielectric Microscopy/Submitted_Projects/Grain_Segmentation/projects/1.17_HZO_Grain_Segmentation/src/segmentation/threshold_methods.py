"""Threshold-based candidate morphology segmentation for finite 2D images."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_local, threshold_otsu
from skimage.measure import label
from skimage.morphology import disk, remove_small_objects


def _image_01(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"Expected a two-dimensional image, received {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Image contains NaN or infinite values")
    low, high = float(array.min()), float(array.max())
    if high == low:
        return np.zeros_like(array)
    return (array - low) / (high - low)


def _cleanup(mask: np.ndarray, *, opening_radius: int, closing_radius: int, min_area: int, fill_holes: bool) -> np.ndarray:
    if opening_radius < 0 or closing_radius < 0 or min_area < 0:
        raise ValueError("Morphology radii and min_area must be non-negative")
    result = np.asarray(mask, dtype=bool).copy()
    if opening_radius:
        result = ndi.binary_opening(result, structure=disk(opening_radius))
    if closing_radius:
        result = ndi.binary_closing(result, structure=disk(closing_radius))
    if fill_holes:
        result = ndi.binary_fill_holes(result)
    if min_area:
        # scikit-image 0.26 renamed ``min_size`` to ``max_size``. Passing one
        # less retains components whose area is exactly ``min_area``.
        result = remove_small_objects(result, max_size=min_area - 1)
    return result.astype(bool)


def threshold_segmentation(
    image: np.ndarray,
    *,
    method: str,
    block_size: int | None = None,
    offset: float = 0.0,
    opening_radius: int = 0,
    closing_radius: int = 0,
    min_area: int = 0,
    fill_holes: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return a cleaned binary candidate mask and recorded threshold details.

    ``method`` is either ``"otsu"`` or ``"adaptive"``. Adaptive offsets are
    applied to a min-max-scaled image, so they are reproducible image-processing
    settings rather than calibrated physical thresholds.
    """
    scaled = _image_01(image)
    if method == "otsu":
        threshold = float(threshold_otsu(scaled)) if np.ptp(scaled) else 1.0
        raw_mask = scaled > threshold
        details: dict[str, Any] = {"threshold_value": threshold, "block_size": None, "offset": None}
    elif method == "adaptive":
        if block_size is None or block_size < 3 or block_size % 2 == 0:
            raise ValueError("Adaptive threshold block_size must be an odd integer >= 3")
        threshold_image = threshold_local(scaled, block_size=block_size, offset=offset, method="gaussian")
        raw_mask = scaled > threshold_image
        details = {
            "threshold_value": float(np.median(threshold_image)),
            "block_size": int(block_size),
            "offset": float(offset),
        }
    else:
        raise ValueError("method must be 'otsu' or 'adaptive'")
    mask = _cleanup(
        raw_mask,
        opening_radius=opening_radius,
        closing_radius=closing_radius,
        min_area=min_area,
        fill_holes=fill_holes,
    )
    details.update(
        {
            "method": method,
            "opening_radius": int(opening_radius),
            "closing_radius": int(closing_radius),
            "min_area": int(min_area),
            "fill_holes": bool(fill_holes),
            "raw_foreground_fraction": float(np.mean(raw_mask)),
            "foreground_fraction": float(np.mean(mask)),
            "component_count": int(label(mask, connectivity=1).max()),
        }
    )
    return mask, details
