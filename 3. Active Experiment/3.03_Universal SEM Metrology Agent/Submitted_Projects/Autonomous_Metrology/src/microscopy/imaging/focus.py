"""Sharpness / focus metrics. Higher = sharper. All denoise first: SEM shot noise fools raw gradients.

Pick one with `sharpness(img, method)`. The harness reports which works best per specimen;
the align owner owns this choice.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage

from microscopy.imaging.preprocess import bin_image, denoise, normalize


def _prep(img: np.ndarray, bin_k: int, sigma: float) -> np.ndarray:
    return denoise(normalize(bin_image(img, bin_k)), sigma)


def tenengrad(img: np.ndarray, bin_k: int = 2, sigma: float = 1.0) -> float:
    a = _prep(img, bin_k, sigma)
    gx, gy = ndimage.sobel(a, 1), ndimage.sobel(a, 0)
    return float(np.mean(gx * gx + gy * gy))


def laplacian_var(img: np.ndarray, bin_k: int = 2, sigma: float = 1.0) -> float:
    return float(np.var(ndimage.laplace(_prep(img, bin_k, sigma))))


def normalized_variance(img: np.ndarray, bin_k: int = 2, sigma: float = 1.0) -> float:
    a = denoise(bin_image(img, bin_k), sigma)  # raw intensities: a percentile stretch would undo the blur loss
    m = float(a.mean())
    return float(a.var() / max(m, 1e-9))


def brenner(img: np.ndarray, bin_k: int = 2, sigma: float = 1.0) -> float:
    a = _prep(img, bin_k, sigma)
    return float(np.mean((a[:, 2:] - a[:, :-2]) ** 2) + np.mean((a[2:, :] - a[:-2, :]) ** 2))


METRICS: dict[str, Callable[..., float]] = {
    "tenengrad": tenengrad, "laplacian_var": laplacian_var,
    "normalized_variance": normalized_variance, "brenner": brenner,
}


def sharpness(img: np.ndarray, method: str = "tenengrad", **kw) -> float:
    return METRICS[method](img, **kw)
