"""Boundary-driven watershed partitions for grayscale microscopy images."""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import sobel
from skimage.morphology import h_minima
from skimage.segmentation import watershed
from skimage.measure import label


def _normalized_gradient(image: np.ndarray, sigma: float) -> np.ndarray:
    smooth = ndi.gaussian_filter(image, sigma=sigma)
    gradient = sobel(smooth).astype(np.float64, copy=False)
    positive = gradient[gradient > 0]
    if positive.size == 0:
        return np.zeros(image.shape, dtype=np.float64)
    scale = float(np.percentile(positive, 95))
    if scale <= 0:
        scale = float(np.max(positive))
    return np.clip(gradient / scale, 0.0, 1.0)


def partition_pair(
    image: np.ndarray, *, sigma: float, depth: float
) -> tuple[dict[str, np.ndarray], np.ndarray, bool]:
    """Return single and two-scale watershed partitions from image boundaries.

    Both partitions share minima extracted from the fine-scale gradient. The
    input is min-max normalized first, so bright and dark grains are treated
    symmetrically.
    """
    array = np.asarray(image)
    if array.ndim != 2 or array.size == 0:
        raise ValueError("image must be a nonempty 2D array")
    if not np.all(np.isfinite(array)):
        raise ValueError("image values must be finite")
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    if not np.isfinite(depth) or not 0 < depth <= 1:
        raise ValueError("depth must be finite and in (0, 1]")

    image01 = array.astype(np.float64, copy=False)
    lo, hi = float(np.min(image01)), float(np.max(image01))
    if hi > lo:
        image01 = (image01 - lo) / (hi - lo)
    else:
        image01 = np.zeros_like(image01)

    fine = _normalized_gradient(image01, float(sigma))
    coarse = _normalized_gradient(image01, 2.0 * float(sigma))
    relief_multi = (fine + coarse) / 2.0
    if not np.any(fine > 0):
        labels = np.ones(array.shape, dtype=np.int32)
        return {"single_scale": labels.copy(), "multi_scale": labels.copy()}, fine, False

    minima = h_minima(fine, float(depth))
    markers = label(minima, connectivity=1).astype(np.int32, copy=False)
    if int(markers.max()) == 0:
        markers.flat[int(np.argmin(fine))] = 1
    informative = int(markers.max()) >= 2
    single = watershed(fine, markers=markers, connectivity=ndi.generate_binary_structure(2, 1)).astype(np.int32)
    multi = watershed(relief_multi, markers=markers, connectivity=ndi.generate_binary_structure(2, 1)).astype(np.int32)
    return {"single_scale": single, "multi_scale": multi}, fine, informative
