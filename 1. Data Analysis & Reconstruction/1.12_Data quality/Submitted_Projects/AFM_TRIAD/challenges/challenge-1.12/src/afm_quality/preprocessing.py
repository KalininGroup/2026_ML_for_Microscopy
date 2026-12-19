"""Shared, orientation-safe numerical helpers for the AFM quality engine.

Conventions
-----------
* Every array is 2-D ``(rows, cols)``: rows are slow-scan lines (y), columns are
  fast-scan samples (x).  Row-wise and column-wise operations are kept explicit.
* Height values passed to these helpers are in nanometres (nm).  The NHF loader
  converts the physical Topography channel from metres to nm.
* ``plane_detrend`` removes a least-squares plane but applies no smoothing.
* Border pixels (``trim_margin_px``) are excluded from every statistic so that
  Gaussian reflection boundaries cannot leak into the features.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter

MAD_TO_STD = 1.4826


def plane_detrend(z: np.ndarray) -> np.ndarray:
    """Remove the ordinary least-squares plane ``a + b*x + c*y`` from ``z``.

    Closed-form centred normal equations give the same fit as a 3-column
    ``lstsq`` (checked in the unit tests) at a fraction of the cost.  No
    smoothing is applied, so pixel-scale detail is untouched.  Non-finite
    pixels are ignored in the fit and remain NaN in the output.
    """
    z = np.asarray(z, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError(f"expected a 2-D array, got shape {z.shape}")
    rows, cols = z.shape
    finite = np.isfinite(z)
    n_fin = int(finite.sum())
    if n_fin < 3:
        raise ValueError("plane_detrend needs at least 3 finite pixels")
    x = np.arange(cols, dtype=np.float64) - 0.5 * (cols - 1)
    y = np.arange(rows, dtype=np.float64) - 0.5 * (rows - 1)
    if n_fin == rows * cols:
        zmean = float(z.mean())
        # Centred moments are separable for a complete rectangular grid.
        sxx = rows * float((x * x).sum())
        syy = cols * float((y * y).sum())
        # sum(x) = sum(y) = 0 for the centred coordinates, so sxy = 0.
        sxz = float(x @ z.sum(axis=0))
        syz = float(y @ z.sum(axis=1))
        b = sxz / sxx
        c = syz / syy
        return (z - zmean) - b * x[None, :] - c * y[:, None]
    yy, xx = np.nonzero(finite)
    xf = x[xx]
    yf = y[yy]
    zf = z[finite]
    zmean = float(zf.mean())
    dz = zf - zmean
    sxx = float((xf * xf).sum())
    syy = float((yf * yf).sum())
    sxy = float((xf * yf).sum())
    sxz = float((xf * dz).sum())
    syz = float((yf * dz).sum())
    det = sxx * syy - sxy * sxy
    b = (sxz * syy - syz * sxy) / det
    c = (syz * sxx - sxz * sxy) / det
    plane = zmean + b * x[None, :] + c * y[:, None]
    out = z - plane
    out[~finite] = np.nan
    return out


def trim_margin(a: np.ndarray, margin: int) -> np.ndarray:
    """Return the interior region excluding ``margin`` pixels on every side."""
    if margin <= 0:
        return a
    if a.shape[0] <= 2 * margin + 8 or a.shape[1] <= 2 * margin + 8:
        raise ValueError(
            f"image {a.shape} is too small for trim margin {margin} px (need > {2 * margin + 8} px per axis)"
        )
    return a[margin:-margin, margin:-margin]


def mad_std(x: np.ndarray) -> float:
    """Robust Gaussian-consistent standard deviation from the MAD."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return 0.0
    med = np.median(x)
    return float(MAD_TO_STD * np.median(np.abs(x - med)))


def pearson_ncc(a: np.ndarray, b: np.ndarray) -> float:
    """Normalised cross-correlation (zero-mean Pearson r) between two arrays."""
    a = np.asarray(a, dtype=np.float64).ravel()
    b = np.asarray(b, dtype=np.float64).ravel()
    if a.size != b.size:
        raise ValueError("arrays must have identical size")
    a = a - a.mean()
    b = b - b.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if denom <= 1e-300:
        return 0.0
    return float((a * b).sum() / denom)


def bandpass(z: np.ndarray, sigma_low: float, sigma_high: float) -> np.ndarray:
    """Difference-of-Gaussians band-pass: ``G(sigma_low) - G(sigma_high)``.

    ``sigma_low == 0`` returns the un-smoothed image minus its high-sigma
    Gaussian.  Reflection boundary handling; no other preprocessing.
    """
    if not (sigma_high > sigma_low >= 0.0):
        raise ValueError(f"require sigma_high > sigma_low >= 0, got {sigma_low}, {sigma_high}")
    hi = gaussian_filter(z, sigma=sigma_high, mode="reflect", truncate=4.0)
    if sigma_low == 0.0:
        return z - hi
    lo = gaussian_filter(z, sigma=sigma_low, mode="reflect", truncate=4.0)
    return lo - hi


def robust_row_col_offsets(h: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Row and column median offsets of a 2-D residual field.

    Returns ``(row_offsets, col_offsets, global_median)``.
    """
    rowmed = np.median(h, axis=1)
    colmed = np.median(h, axis=0)
    g = float(np.median(h))
    return rowmed - g, colmed - g, g


def fill_nonfinite(pair: list[np.ndarray]) -> tuple[list[np.ndarray], int, bool]:
    """Replace non-finite pixels by the finite global median (with a warning flag).

    Returns ``(arrays, n_replaced, any_replaced)``.
    """
    out = []
    n_bad = 0
    for a in pair:
        a = np.array(a, dtype=np.float64, copy=True)
        bad = ~np.isfinite(a)
        nb = int(bad.sum())
        if nb:
            med = float(np.median(a[~bad])) if (~bad).any() else 0.0
            a[bad] = med
            n_bad += nb
        out.append(a)
    return out, n_bad, n_bad > 0
