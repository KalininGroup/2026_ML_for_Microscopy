"""AFM utilities: levelling, roughness, trace/retrace consistency."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def plane_level(z, mask=None, order=1):
    """Subtract a least-squares polynomial surface (order 1 = plane)."""
    z = np.asarray(z, float)
    m = np.isfinite(z) if mask is None else (mask & np.isfinite(z))
    R, C = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    r = (R - z.shape[0] / 2) / max(z.shape[0], 1)
    c = (C - z.shape[1] / 2) / max(z.shape[1], 1)
    cols = [np.ones_like(r), r, c]
    if order >= 2:
        cols += [r * r, r * c, c * c]
    D = np.stack(cols, -1)
    coef, *_ = np.linalg.lstsq(D[m], z[m], rcond=None)
    return z - D @ coef


def line_level(z, mask=None):
    """Median line levelling (removes AFM per-line offsets)."""
    z = np.asarray(z, float).copy()
    for i in range(z.shape[0]):
        row = z[i]
        m = np.isfinite(row) if mask is None else (mask[i] & np.isfinite(row))
        if m.sum() > 3:
            z[i] -= np.median(row[m])
    return z


def roughness(z, mask=None, level="plane"):
    """ISO 25178-style areal parameters of a window (same units as z).

    Sa: mean |z|, Sq: rms, Sz: max peak-to-valley, Ssk, Sku.
    The window is levelled with a plane by default (documented choice:
    removes sample tilt, keeps all lateral wavelengths up to the window size).
    """
    z = np.asarray(z, float)
    m = np.isfinite(z) if mask is None else (mask & np.isfinite(z))
    if m.sum() < 16:
        return {k: np.nan for k in ("Sa", "Sq", "Sz", "Ssk", "Sku", "n")}
    if level == "plane":
        z = plane_level(z, m, 1)
    elif level == "quadratic":
        z = plane_level(z, m, 2)
    v = z[m] - z[m].mean()
    sq = np.sqrt(np.mean(v ** 2))
    return {"Sa": float(np.mean(np.abs(v))), "Sq": float(sq), "Sz": float(v.max() - v.min()),
            "Ssk": float(np.mean(v ** 3) / sq ** 3) if sq > 0 else 0.0,
            "Sku": float(np.mean(v ** 4) / sq ** 4) if sq > 0 else 0.0, "n": int(m.sum())}


def trace_retrace_agreement(trace, retrace, max_shift=10):
    """Best integer x-shift between trace and retrace + residual statistics.

    The residual after alignment is an empirical AFM noise/artefact floor
    used as the uncertainty of AFM-derived relief evidence.
    """
    best = None
    for s in range(-max_shift, max_shift + 1):
        a = trace[:, max(0, s):trace.shape[1] + min(0, s)]
        b = retrace[:, max(0, -s):retrace.shape[1] + min(0, -s)]
        r = np.corrcoef(a.ravel(), b.ravel())[0, 1]
        if best is None or r > best[1]:
            best = (s, r)
    s = best[0]
    a = trace[:, max(0, s):trace.shape[1] + min(0, s)]
    b = retrace[:, max(0, -s):retrace.shape[1] + min(0, -s)]
    d = plane_level(a - b)
    return {"x_shift_px": int(s), "pearson_r": float(best[1]), "residual_rms": float(np.nanstd(d)),
            "residual_mad": float(1.4826 * np.nanmedian(np.abs(d - np.nanmedian(d))))}


def local_rms(z, size):
    """Local RMS roughness (std in a sliding window) after removing local mean."""
    z = np.nan_to_num(z)
    m1 = ndi.uniform_filter(z, size)
    m2 = ndi.uniform_filter(z * z, size)
    return np.sqrt(np.maximum(m2 - m1 * m1, 0))
