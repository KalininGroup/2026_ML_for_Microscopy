"""Patch-agreement check: do the parts of a placed box agree with the whole?

A rigid fit can come back to the same pose on every restart (it is stable) and still be biased
when the high-mag volume is warped relative to the medium one: the rigid pose then averages
over parts that want to sit in different places. This check holds the fitted pose, splits the
template into the same 4 x 4 in-plane patches as patch-robust NCC (full depth), and finds for
each patch the local 3D shift (within +-R medium voxels, sub-voxel by a parabola per axis)
that maximises that patch's NCC. If the box is placed correctly and the specimen is not
warped, every patch's best shift is near zero. The disagreement is the weighted RMS of the
patch shifts about their weighted mean, in nm.

Label rule: a "reliable" placement stays reliable only if the disagreement is small (see
apply_patch_check for the three variants under test); otherwise it becomes "uncertain". Like
the learned check, it can only demote and never moves a placement. Not part of the pipeline yet.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import affine_transform

from hackathon_alignment.align import bandpass, downsample, standardize
from hackathon_alignment.depth_ideas import patch_grid

AGREE_TOL_NM = 4.0
MIN_INSIDE = 0.5


def _ncc(a: NDArray, b: NDArray) -> float:
    m = np.isfinite(a)
    if m.mean() < MIN_INSIDE:
        return np.nan
    a, b = a[m], b[m]
    a, b = a - a.mean(), b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else np.nan


def _parabola(fm: float, f0: float, fp: float) -> float:
    den = fm - 2 * f0 + fp
    if not np.all(np.isfinite([fm, f0, fp])) or den >= 0:
        return 0.0
    return float(np.clip(0.5 * (fm - fp) / den, -0.5, 0.5))


def patch_shifts(medium: NDArray, high: NDArray, matrix: NDArray, scale_zyx, radius: int = 3,
                 n: int = 4, smoothing: float = 1.0, highpass_sigma: float = 10.0) -> dict:
    """Best local shift (template/medium voxels, z y x) of each patch at the fitted pose.

    matrix: 4x4 pull matrix, high-mag voxel -> medium voxel (as in results.json).
    scale_zyx: high voxel size / medium voxel size."""
    scale = np.broadcast_to(np.asarray(scale_zyx, float), (3,))
    tm = standardize(bandpass(downsample(high, scale), smoothing, highpass_sigma))
    M = np.asarray(matrix, float)
    A = M[:3, :3] @ np.diag(1.0 / scale)  # template voxel -> medium voxel
    b = M[:3, 3]
    # crop the medium around the box (plus margin), filter it as the fit does
    R = radius
    corners = np.array([[z, y, x] for z in (-R, tm.shape[0] + R) for y in (-R, tm.shape[1] + R)
                        for x in (-R, tm.shape[2] + R)], float)
    mc = corners @ A.T + b
    lo = np.maximum(np.floor(mc.min(0)).astype(int) - 2, 0)
    hi = np.minimum(np.ceil(mc.max(0)).astype(int) + 3, medium.shape)
    lo[0], hi[0] = 0, medium.shape[0]  # full depth, like the fit's crop
    crop = np.asarray(medium[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]], np.float32)
    vol = standardize(bandpass(crop, smoothing, highpass_sigma))
    # sample on the template grid extended by R voxels on every side (template coordinates)
    shp = tuple(int(s) + 2 * R for s in tm.shape)
    off = b - lo + A @ np.full(3, -float(R))
    V = affine_transform(vol, A, offset=off, output_shape=shp, order=1, cval=np.nan, prefilter=False)
    sl, w = patch_grid(tm, n=n)
    out = []
    rng = range(-R, R + 1)
    for s, wi in zip(sl, w):
        t = tm[s]
        z0, z1 = s[0].start or 0, s[0].stop or tm.shape[0]
        y0, y1, x0, x1 = s[1].start, s[1].stop, s[2].start, s[2].stop
        C = np.full((2 * R + 1,) * 3, np.nan)
        for i, dz in enumerate(rng):
            for j, dy in enumerate(rng):
                for k, dx in enumerate(rng):
                    C[i, j, k] = _ncc(V[R + z0 + dz:R + z1 + dz, R + y0 + dy:R + y1 + dy, R + x0 + dx:R + x1 + dx], t)
        if not np.isfinite(C).any() or not np.isfinite(C[R, R, R]):
            continue
        i, j, k = np.unravel_index(np.nanargmax(C), C.shape)
        sub = []
        for ax, idx in enumerate((i, j, k)):
            if 0 < idx < 2 * R:
                pm = [i, j, k]
                pm[ax] = idx - 1
                pp = [i, j, k]
                pp[ax] = idx + 1
                sub.append(_parabola(C[tuple(pm)], C[i, j, k], C[tuple(pp)]))
            else:
                sub.append(0.0)
        d = np.array([i, j, k], float) - R + np.array(sub)
        out.append({"patch": [int(y0), int(x0)], "weight": float(wi), "shift_vox": d.round(3).tolist(),
                    "ncc_best": float(C[i, j, k]), "ncc_zero": float(C[R, R, R]),
                    "at_edge": bool(max(abs(i - R), abs(j - R), abs(k - R)) == R)})
    return {"patches": out, "radius": R}


def agreement(res: dict, voxel_nm: float) -> dict:
    """Weighted RMS of patch shifts about their weighted mean (nm), plus the mean shift itself."""
    P = res["patches"]
    if len(P) < 4:
        return {"disagreement_nm": float("nan"), "mean_shift_nm": float("nan"), "n_patches": len(P)}
    d = np.array([p["shift_vox"] for p in P]) * voxel_nm
    w = np.array([p["weight"] for p in P])
    mu = (w[:, None] * d).sum(0) / w.sum()
    r = np.sqrt((w * ((d - mu) ** 2).sum(1)).sum() / w.sum())
    rz = np.sqrt((w * (d[:, 0] - mu[0]) ** 2).sum() / w.sum())
    ryx = np.sqrt((w * ((d[:, 1:] - mu[1:]) ** 2).sum(1)).sum() / w.sum())
    return {"disagreement_nm": float(r), "disagreement_z_nm": float(rz), "disagreement_yx_nm": float(ryx),
            "mean_shift_nm": mu.round(3).tolist(),
            "n_patches": len(P), "n_at_edge": int(sum(p["at_edge"] for p in P))}


def apply_patch_check(label: str, agree: dict, tol_nm: float = AGREE_TOL_NM, key: str = "disagreement_nm") -> str:
    """Demote reliable -> uncertain when the patches disagree (agree[key]) by more than tol_nm (or
    cannot be measured). Other labels are unchanged.

    Variants fixed before the benchmark run (patch-check.yml): V1 key disagreement_nm, 4 nm;
    V2 key disagreement_yx_nm, 4 nm (per-patch depth is noise-limited: ts_003, which reproduces
    to 0.4 nm across reconstructions, has 5.4 nm depth disagreement); V3 key disagreement_nm with
    tol = 95th percentile over the standard benchmark's reliable cases within 4 nm of the truth."""
    if label != "reliable":
        return label
    d = agree.get(key, float("nan"))
    return "reliable" if np.isfinite(d) and d <= tol_nm else "uncertain"
