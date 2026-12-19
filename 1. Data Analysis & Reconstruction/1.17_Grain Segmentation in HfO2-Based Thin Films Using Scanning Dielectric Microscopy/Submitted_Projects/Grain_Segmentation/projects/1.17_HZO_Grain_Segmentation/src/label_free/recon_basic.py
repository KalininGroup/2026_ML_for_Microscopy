"""Training-free reconstructions R1, R2 and the reliability map used by R5. Inputs are never modified.

Lag model (synthetic generator and real measurement): F(x) = m(x + c/2), B(x) = m(x - c/2) along the fast axis x.
R2: B is registered to F (sub-pixel phase correlation); both are moved half-way so the output sits in the mid frame;
the residual difference component proportional to the fast-axis gradient (coefficient c) is removed from each direction
(F_c = F' - c gx / 2, B_c = B' + c gx / 2). To first order this correction cancels in the average, so R2 equals the
registered mid-frame mean; the correction matters for the reliability map and for the Noise2Noise training pairs.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter, shift as nd_shift
from skimage.registration import phase_cross_correlation


def r1_row_median(img: np.ndarray) -> np.ndarray:
    """Per-row median line correction (order-0 flattening): subtract each scan line's median, restore the global median."""
    return img - np.median(img, axis=1, keepdims=True) + np.median(img)


def lag_corrected_pair(f: np.ndarray, b: np.ndarray, upsample: int = 20):
    """Return F_c, B_c (mid frame, lag-corrected), lag coefficient c (px), registration shift of B onto F, gx."""
    sh, _, _ = phase_cross_correlation(f - f.mean(), b - b.mean(), upsample_factor=upsample)
    sh = np.asarray(sh, float)
    f2 = nd_shift(f, -sh / 2, order=3, mode="nearest")
    b2 = nd_shift(b, sh / 2, order=3, mode="nearest")
    mean, diff = (f2 + b2) / 2, f2 - b2
    gx = np.gradient(gaussian_filter(mean, 1.0), axis=1)
    c = float(np.sum(diff * gx) / max(np.sum(gx * gx), 1e-12))
    return f2 - c * gx / 2, b2 + c * gx / 2, c, sh, gx


def r2_average(f, b):
    fc, bc, c, sh, gx = lag_corrected_pair(f, b)
    return (fc + bc) / 2, dict(lag_c_px=c, reg_dy=float(sh[0]), reg_dx=float(sh[1]))


def reliability_z(fc: np.ndarray, bc: np.ndarray, sigma_hat: float) -> np.ndarray:
    """z = |F_c - B_c| / (sqrt(2) sigma_hat); sigma_hat from DEVELOPMENT data only."""
    return np.abs(fc - bc) / (np.sqrt(2) * sigma_hat)


def noise_sigma(fc, bc) -> float:
    return float((fc - bc)[4:-4, 4:-4].std() / np.sqrt(2))
