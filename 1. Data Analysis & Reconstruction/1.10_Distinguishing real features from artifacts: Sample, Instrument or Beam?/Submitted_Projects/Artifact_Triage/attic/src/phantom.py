"""Synthetic basement-membrane phantoms with known geometry.

v2: thickness is defined PERPENDICULAR to the centreline (distance-based
rasterisation), so a Euclidean measurement recovers it. v1 used a vertical
band, which under-reports thickness wherever the curve slopes.
"""
from __future__ import annotations
import numpy as np
from scipy.ndimage import gaussian_filter, rotate, distance_transform_edt
from skimage.draw import disk


def _smooth_1d(rng, n, scale, lo, hi):
    """Smooth random profile with n samples, values in [lo, hi]."""
    k = max(3, int(n / scale))
    ctrl = rng.uniform(lo, hi, k)
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), ctrl)


def _centreline(rng, size, max_slope=0.35):
    """Bounded-slope random walk, y(x)."""
    k = 16
    xs = np.linspace(0, size - 1, k + 1)
    y = np.cumsum(rng.normal(0.0, max_slope * (size / k), k + 1))
    y -= y.mean()
    y += size * 0.5
    y = np.clip(y, size * 0.15, size * 0.85)
    return np.interp(np.arange(size), xs, y)


def membrane_phantom(size=512, thickness=(2.5, 8.0), n_beads=0,
                     angle=0.0, noise=0.06, blur=1.2, seed=0):
    """Return (image, gt_mask, meta). gt_mask is the membrane ribbon only.

    Beads are drawn into the image but NOT into gt_mask: they are the
    label noise a segmenter must not absorb into the membrane.
    """
    rng = np.random.default_rng(seed)

    y = _centreline(rng, size)
    xi = np.arange(size)
    yi = np.clip(np.round(y).astype(int), 0, size - 1)
    t = _smooth_1d(rng, size, 25, thickness[0], thickness[1])

    poly = np.zeros((size, size), bool)
    poly[yi, xi] = True

    dist, inds = distance_transform_edt(~poly, return_indices=True)
    tmap = np.zeros((size, size), np.float32)
    tmap[yi, xi] = t
    t_at = tmap[inds[0], inds[1]]                 # local thickness at each pixel
    mask = dist <= (t_at / 2.0)                   # perpendicular ribbon

    beads = np.zeros((size, size), bool)
    for _ in range(n_beads):
        cx = int(rng.integers(10, size - 10))
        r = float(rng.uniform(4, 11))
        cy = int(y[cx] + rng.choice([-1, 1]) * (t[cx] / 2.0 + r * 0.5))
        rr, cc = disk((cy, cx), r, shape=(size, size))
        beads[rr, cc] = True

    dark = mask | beads
    if angle:
        dark = rotate(dark.astype(np.float32), angle, order=0,
                      reshape=False, mode="constant") > 0.5
        mask = rotate(mask.astype(np.float32), angle, order=0,
                      reshape=False, mode="constant") > 0.5

    image = 1.0 - dark.astype(np.float32)
    image = gaussian_filter(image, blur)
    image = image + rng.normal(0.0, noise, image.shape)
    image = (image - image.min()) / (image.max() - image.min() + 1e-8)

    meta = {"true_thickness_px": float(np.median(t)),
            "true_area_px": float(mask.sum()),
            "n_beads": n_beads, "angle": angle, "seed": seed}
    return image.astype(np.float32), mask, meta