"""Basic preprocessing: float conversion, robust normalisation, denoising, binning, profiles."""

from __future__ import annotations

import numpy as np
from scipy import ndimage


def to_float(img: np.ndarray) -> np.ndarray:
    """uint16 frame -> float32 in [0, 1]."""
    return np.asarray(img, dtype=np.float32) / 65535.0


def normalize(img: np.ndarray, lo_pct: float = 0.5, hi_pct: float = 99.5) -> np.ndarray:
    """Percentile stretch to [0, 1] (robust to hot pixels and dust)."""
    a = np.asarray(img, dtype=np.float32)
    lo, hi = np.percentile(a, (lo_pct, hi_pct))
    return np.clip((a - lo) / max(float(hi - lo), 1e-9), 0.0, 1.0)


def denoise(img: np.ndarray, sigma: float = 1.5, method: str = "gaussian") -> np.ndarray:
    """Shot noise is strong at low dose: smooth before edges/metrics. method: gaussian | median."""
    a = np.asarray(img, dtype=np.float32)
    if method == "median":
        return ndimage.median_filter(a, size=max(round(2 * sigma + 1), 3))
    return ndimage.gaussian_filter(a, sigma)


def bin_image(img: np.ndarray, k: int) -> np.ndarray:
    """k x k block mean (fast downsample, also averages noise)."""
    a = np.asarray(img, dtype=np.float32)
    if k <= 1:
        return a
    h, w = a.shape[0] // k * k, a.shape[1] // k * k
    return a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))


def view8(img: np.ndarray, max_px: int | None = None) -> np.ndarray:
    """8-bit, contrast-stretched, optionally binned so the long side <= max_px (dashboard, Claude)."""
    a = np.asarray(img, dtype=np.float32)
    if max_px and max(a.shape) > max_px:
        a = bin_image(a, int(np.ceil(max(a.shape) / max_px)))
    return (normalize(a) * 255).astype(np.uint8)


def line_profile(img: np.ndarray, p0: tuple[float, float], p1: tuple[float, float], width: int = 5,
                 n: int | None = None) -> np.ndarray:
    """Intensity along p0 -> p1 ((u, v) pixels), averaged over `width` px perpendicular to the line."""
    a = np.asarray(img, dtype=np.float32)
    (u0, v0), (u1, v1) = p0, p1
    length = float(np.hypot(u1 - u0, v1 - v0))
    n = n or max(int(length), 2)
    t = np.linspace(0, 1, n)
    du, dv = (u1 - u0) / max(length, 1e-9), (v1 - v0) / max(length, 1e-9)
    offs = np.arange(width) - (width - 1) / 2
    uu = u0 + t[None, :] * (u1 - u0) - offs[:, None] * dv
    vv = v0 + t[None, :] * (v1 - v0) + offs[:, None] * du
    return ndimage.map_coordinates(a, [vv, uu], order=1, mode="nearest").mean(axis=0)
