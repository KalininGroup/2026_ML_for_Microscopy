"""Shared scoring for layered scans: per-height GP, Z PCHIP, SJ inversion.

Two potential targets are reported side by side:

* ``energy_ref``    — the original target, SJ inversion of the dense data.
* ``energy_smooth`` — the same inversion after a 2-pixel (0.2 Å) Gaussian in XY
  on every height plane. The dense CoPc data carry pixel-scale texture that is
  strongly correlated along Z (see reports/floor). Integrated twice, it alone
  puts ~4.7 meV between the two targets, which no sparse scan can predict.
  The smooth target keeps every Å-scale feature (correlation lengths ≥ 1.8 Å).

Only this module and the study scripts read reference volumes. Acquisition code
never imports it.
"""
from pathlib import Path
import hashlib

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter

from active_eval import grid, split, invert, MEV, rms
from gp_xy import predict

SIGMA_PX = 2


def test_columns():
    """P3 held-out lattice: 451 native (iy, ix) indices."""
    ids = np.arange(2, 200, 5)
    return grid([ids, ids])[split(ids)[2].ravel()]


def smooth_columns(cache, native, ij, sigma=SIGMA_PX):
    """Δf after the XY Gaussian, at native columns ij, shape (len(ij), nz)."""
    z = native[2]
    df = np.load(cache / "FrequencyShift.npy", mmap_mode="r")
    smooth = np.empty((len(ij), len(z)))
    for k0 in range(0, len(z), 200):
        block = np.asarray(df[:, :, k0:k0 + 200], dtype=float)
        smooth[:, k0:k0 + 200] = gaussian_filter(block, (sigma, sigma, 0), mode="nearest")[tuple(ij.T)]
    return smooth


def targets(cache, native, params, ij, sigma=SIGMA_PX):
    """Return (energy_ref, energy_smooth) in meV at native columns ij, cached on disk."""
    ij = np.asarray(ij, dtype=np.int64)
    key = hashlib.sha256(ij.tobytes() + str(sigma).encode()).hexdigest()[:16]
    path = cache / f"smooth_targets_{key}.npz"
    if path.exists():
        with np.load(path) as data:
            return data["ref"], data["smooth"]
    z = native[2]
    smooth = smooth_columns(cache, native, ij, sigma)
    u_smooth = invert(z * 1e-10, smooth, *params)[1] / MEV
    u_ref = np.load(cache / "energy_J.npy", mmap_mode="r")[tuple(ij.T)].astype(float) / MEV
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, ref=u_ref, smooth=u_smooth)
    tmp.replace(path)
    return u_ref, u_smooth


def layers(rows, col=3):
    """Split (n,6) rows into [(z, xy (m,2), values (m,))] ordered by increasing z."""
    out = []
    for h in np.unique(rows[:, 2]):
        sub = rows[rows[:, 2] == h]
        sub = sub[np.lexsort((sub[:, 1], sub[:, 0]))]     # same site order on every layer
        out.append((h, sub[:, :2], sub[:, col]))
    return out


def reconstruct(rows, query, col=3, covariate=None, variant="iso"):
    """Per-height isotropic Matérn GP to query (q,2) Å. Returns (heights, mean (q, nz)).

    covariate: optional callable(xy (m,2)) -> (m,) extra regressor. When given, each
    height is fitted as v = a + b·c(xy) + GP residual by least squares (P7 current prior).
    """
    planes = layers(rows, col)
    heights = np.array([p[0] for p in planes])
    mean = np.empty((len(query), len(planes)))
    shared = all(len(p[1]) == len(planes[0][1]) and np.array_equal(p[1], planes[0][1]) for p in planes)
    if shared and covariate is None:
        obs = np.column_stack([p[2] for p in planes])
        return heights, predict(planes[0][1], obs, query, variant)[0]
    candidates = [] if covariate is None else (covariate if isinstance(covariate, (list, tuple)) else [covariate])
    chosen = []
    for k, (h, xy, v) in enumerate(planes):
        # Pick the candidate regressor (e.g. current map blurred to this height's
        # footprint) with the smallest in-sample residual. Two parameters only.
        # Use it only when it explains at least half of the plane's variance.
        best = None
        for j, cand in enumerate(candidates):
            a = np.column_stack([np.ones(len(v)), cand(xy)])
            coef = np.linalg.lstsq(a, v, rcond=None)[0]
            r2 = 1 - np.sum((v - a @ coef) ** 2) / max(np.sum((v - v.mean()) ** 2), 1e-30)
            if r2 >= 0.5 and (best is None or r2 > best[0]):
                best = (r2, j, coef, a)
        if best is None:
            chosen.append(-1)
            mean[:, k] = predict(xy, v[:, None], query, variant)[0][:, 0]
            continue
        r2, j, coef, a = best
        chosen.append(j)
        resid = v - a @ coef
        mean[:, k] = (predict(xy, resid[:, None], query, variant)[0][:, 0]
                      + coef[0] + coef[1] * candidates[j](query))
    reconstruct.last_choice = chosen
    return heights, mean


def potential(heights, mean, native, params):
    z = native[2]
    f = PchipInterpolator(heights, mean, axis=1)(z)
    return f, invert(z * 1e-10, f, *params)[1] / MEV


def score(rows, cache, native, params, ij=None, col=3, covariate=None, variant="iso", zmin=None):
    """Potential RMSE (meV) against both targets, plus near-surface Δf RMSE (Hz)."""
    ij = test_columns() if ij is None else ij
    query = np.column_stack([native[0][ij[:, 0]], native[1][ij[:, 1]]])
    heights, mean = reconstruct(rows, query, col, covariate, variant)
    u_ref, u_smooth = targets(cache, native, params, ij)
    f, u = potential(heights, mean, native, params)
    z = native[2]
    df = np.load(cache / "FrequencyShift.npy", mmap_mode="r")[tuple(ij.T)].astype(float)
    out = dict(energy_meV=rms(u - u_ref), smooth_meV=rms(u - u_smooth),
               near_Hz=rms((f - df)[:, z <= 5]),
               smooth_near_meV=rms((u - u_smooth)[:, z <= 5]))
    if zmin is not None:
        keep = z >= zmin
        out.update(smooth_above_zmin_meV=rms((u - u_smooth)[:, keep]),
                   near_above_zmin_Hz=rms((f - df)[:, keep & (z <= 5)]))
    return out
