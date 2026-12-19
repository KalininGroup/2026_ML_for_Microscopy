"""Calibrated evidence statistics for ROI-level reasoning."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def ring_of(mask, inner=4, outer=15, valid=None):
    r = ndi.binary_dilation(mask, iterations=outer) & ~ndi.binary_dilation(mask, iterations=inner)
    return r if valid is None else (r & valid)


def contrast(img, mask, ring):
    a = img[mask]
    b = img[ring]
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan
    return float(a.mean() - b.mean())


def perm_z(img, mask, valid, inner=4, outer=15, n=60, seed=0, max_tries=600, pixel_subset=None):
    """ROI-minus-ring contrast, z-scored against the same statistic for the
    same-shaped ROI translated to random positions inside the valid area.

    This calibrates for spatial autocorrelation, edge effects of the
    detector and texture, which analytic (iid) standard errors ignore.
    Returns (observed, z, n_null).
    """
    rng = np.random.default_rng(seed)
    if pixel_subset is not None:
        mask_eval = mask & pixel_subset
    else:
        mask_eval = mask
    ring = ring_of(mask, inner, outer, valid)
    obs = contrast(img, mask_eval, ring)
    rr, cc = np.nonzero(ndi.binary_dilation(mask, iterations=outer))
    r0, r1, c0, c1 = rr.min(), rr.max() + 1, cc.min(), cc.max() + 1
    sub_m = mask[r0:r1, c0:c1]
    sub_e = mask_eval[r0:r1, c0:c1]
    sub_r = ring[r0:r1, c0:c1]
    H, W = img.shape
    h, w = sub_m.shape
    if h >= H or w >= W:
        return obs, np.nan, 0
    null = []
    tries = 0
    while len(null) < n and tries < max_tries:
        tries += 1
        y = rng.integers(0, H - h)
        x = rng.integers(0, W - w)
        if abs(y - r0) < h / 2 and abs(x - c0) < w / 2:
            continue
        v = valid[y:y + h, x:x + w]
        if (v[sub_m].mean() < 0.95) or (v[sub_r].mean() < 0.8):
            continue
        win = img[y:y + h, x:x + w]
        e = sub_e & v
        if pixel_subset is not None:
            e = e & pixel_subset[y:y + h, x:x + w]
        c = contrast(win, e, sub_r & v)
        if np.isfinite(c):
            null.append(c)
    if len(null) < 10:
        return obs, np.nan, len(null)
    null = np.array(null)
    sd = 1.4826 * np.median(np.abs(null - np.median(null))) + 1e-12
    return obs, float((obs - np.median(null)) / sd), len(null)
