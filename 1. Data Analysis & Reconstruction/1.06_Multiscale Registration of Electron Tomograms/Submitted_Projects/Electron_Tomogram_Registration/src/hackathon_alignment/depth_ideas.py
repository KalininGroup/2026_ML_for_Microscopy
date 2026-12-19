"""Building blocks for the depth-bottleneck variants (run 50077335503). The final pipeline uses the
patch-robust NCC (adopted: it passed the rule); the others were tested and dropped.

* physics forward model (``fit_transfer`` / ``apply_transfer``): fit how the medium-mag
  tomogram's transfer differs from the downsampled high-mag one (Gaussian blur in-plane and
  along z, the missing wedge of a tilt series about y, a gain and a white noise floor) by
  matching binned power spectra, then filter the template with the fitted noise-free transfer,
  so the two volumes are compared like with like.
* 3D MIND (``mind3d``): the MIND self-similarity descriptor in 3D (6 neighbours).
* specimen mask (``specimen_mask``): where a volume holds specimen rather than empty ice or
  vacuum (smoothed local standard deviation, Otsu threshold).
* patch-robust NCC (``patch_grid`` / ``patch_ncc``): NCC per in-plane patch, aggregated with
  weights from the template patch's structure, capped so no patch dominates.
* multi-slab 2D evidence (``slab_map``): the template split into depth slabs, each matched to
  medium slabs at the same spacing, best over the starting depth.
"""

from __future__ import annotations

import typing

import numpy as np
from scipy.ndimage import gaussian_filter

if typing.TYPE_CHECKING:
    from numpy.typing import NDArray


# ------------------------------------------------------------- physics forward model


def _hann3(shape) -> NDArray:
    w = [np.hanning(n) if n > 2 else np.ones(n) for n in shape]
    return w[0][:, None, None] * w[1][None, :, None] * w[2][None, None, :]


def _binned_power(vol: NDArray, nb: int = 6):
    """Mean power per (|kz|, |ky|, |kx|) bin (cycles/voxel, nb bins each over 0-0.5)."""
    v = np.asarray(vol, np.float64)
    v = (v - v.mean()) * _hann3(v.shape)
    P = np.abs(np.fft.rfftn(v)) ** 2 / v.size
    kz = np.abs(np.fft.fftfreq(v.shape[0]))[:, None, None]
    ky = np.abs(np.fft.fftfreq(v.shape[1]))[None, :, None]
    kx = np.abs(np.fft.rfftfreq(v.shape[2]))[None, None, :]
    idx = [np.minimum((np.broadcast_to(k, P.shape) / 0.5 * nb).astype(int), nb - 1) for k in (kz, ky, kx)]
    flat = (idx[0] * nb + idx[1]) * nb + idx[2]
    s = np.bincount(flat.ravel(), P.ravel(), nb**3)
    n = np.bincount(flat.ravel(), minlength=nb**3)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s / n, n


def _wedge_weight(kz, kx, tilt_deg: float | None, soft_deg: float = 6.0):
    if tilt_deg is None:
        return np.ones(np.broadcast(kz, kx).shape)
    ang = np.degrees(np.arctan2(np.abs(kz), np.abs(kx)))
    return np.clip((tilt_deg + soft_deg / 2 - ang) / soft_deg, 0.0, 1.0)


def _transfer_power(kz, ky, kx, sxy, sz, tilt):
    return np.exp(-4 * np.pi**2 * (sxy**2 * (kx**2 + ky**2) + sz**2 * kz**2)) * _wedge_weight(kz, kx, tilt)


def fit_transfer(tmpl: NDArray, medium: NDArray, nb: int = 6,
                 tilts=(40.0, 50.0, 60.0, 65.0, 70.0, 75.0, 80.0, None), kmin: float = 0.06) -> dict:
    """Fit P_medium(k) ~ g |H(k)|^2 P_tmpl(k) + N over binned power spectra (log least squares).

    H = Gaussian blur (sxy in-plane, sz along z, voxels) x missing wedge (tilt about y, +-tilt
    deg; None = no wedge). Frequencies below kmin (cycles/voxel) are left out (the 3D score
    band-passes them away). Returns the fitted parameters and the residual cost of each tilt."""
    from scipy.optimize import least_squares

    Pt, nt = _binned_power(tmpl, nb)
    Pm, nm = _binned_power(medium, nb)
    c = (np.arange(nb) + 0.5) * 0.5 / nb
    KZ, KY, KX = np.meshgrid(c, c, c, indexing="ij")
    KZ, KY, KX = KZ.ravel(), KY.ravel(), KX.ravel()
    ok = (nt > 0) & (nm > 0) & np.isfinite(Pt) & np.isfinite(Pm) & (Pt > 0) & (Pm > 0) & (np.hypot(np.hypot(KZ, KY), KX) > kmin)
    best, costs = None, {}
    for tilt in tilts:
        def res(p, tilt=tilt):
            g, sxy, sz, N = np.exp(p[0]), p[1], p[2], np.exp(p[3])
            model = g * _transfer_power(KZ[ok], KY[ok], KX[ok], sxy, sz, tilt) * Pt[ok] + N
            return np.log(Pm[ok]) - np.log(model)

        p0 = [np.log(np.median(Pm[ok] / Pt[ok])), 0.5, 1.0, np.log(np.min(Pm[ok]) * 0.5)]
        r = least_squares(res, p0, bounds=([-30, 0, 0, -60], [30, 4, 8, 30]))
        cand = {"tilt": tilt, "sxy": float(r.x[1]), "sz": float(r.x[2]), "gain": float(np.exp(r.x[0])),
                "noise": float(np.exp(r.x[3])), "cost": float(np.mean(r.fun**2))}
        costs[str(tilt)] = cand["cost"]
        if best is None or cand["cost"] < best["cost"]:
            best = cand
    return best | {"costs": costs}


def apply_transfer(tmpl: NDArray, fit: dict, pad: int = 8) -> NDArray[np.float32]:
    """Template filtered with the fitted noise-free transfer H (amplitude), z reflect-padded."""
    v = np.pad(np.asarray(tmpl, np.float64), ((pad, pad), (0, 0), (0, 0)), mode="reflect")
    kz = np.fft.fftfreq(v.shape[0])[:, None, None]
    ky = np.fft.fftfreq(v.shape[1])[None, :, None]
    kx = np.fft.rfftfreq(v.shape[2])[None, None, :]
    H = np.sqrt(_transfer_power(kz, ky, kx, fit["sxy"], fit["sz"], fit["tilt"]))
    out = np.fft.irfftn(np.fft.rfftn(v - v.mean()) * H, s=v.shape, axes=(0, 1, 2)) + v.mean()
    return out[pad:-pad].astype(np.float32)


# --------------------------------------------------------------------------- 3D MIND


def mind3d(vol: NDArray, offset: int = 1, sigma: float = 1.0) -> NDArray[np.float32]:
    """MIND in 3D, shape (6, Z, Y, X): exp(-D(p, r) / V(p)) for r = +-offset along z, y, x,
    D = Gaussian-weighted patch SSD, V = mean over r; each channel standardised. Directions
    are tied to the axes (the joint fit's rotation is ~1 deg, so they stay aligned)."""
    v = np.asarray(np.where(np.isfinite(vol), vol, 0.0), np.float64)
    offs = [(offset, 0, 0), (-offset, 0, 0), (0, offset, 0), (0, -offset, 0), (0, 0, offset), (0, 0, -offset)]
    D = np.stack([gaussian_filter((v - np.roll(v, o, axis=(0, 1, 2))) ** 2, sigma) for o in offs])
    V = D.mean(axis=0)
    mv = float(V.mean())
    V = np.clip(V, 1e-3 * mv, 1e3 * mv)
    M = np.exp(-D / V)
    M /= M.max(axis=0, keepdims=True)
    out = []
    for m in M:
        s = m.std()
        out.append((m - m.mean()) / (s if s > 0 else 1.0))
    return np.stack(out).astype(np.float32)


# ------------------------------------------------------------------- 3D membrane surfaces


def membrane3d(vol: NDArray, sigmas=(1.0, 1.5), keep: float = 0.08, blur: float = 1.0) -> NDArray[np.float32]:
    """3D membrane-surface map, shape (1, Z, Y, X), for the "mind" slot of the 3D score.

    Membranes are thin dark sheets: across a sheet the intensity has a minimum (one large
    positive Hessian eigenvalue l1), along it little curvature (l2, l3 near 0). Sheetness
    = max(l1 - max(|l2|, |l3|), 0), scale-normalised (sigma^2) and maximised over sigmas. The
    top `keep` fraction of voxels is the membrane mask; it is blurred by `blur` voxels so the
    correlation of two masks falls off smoothly with distance (a soft chamfer match), and
    standardised. Classical filter, CPU only, no training."""
    from skimage.feature import hessian_matrix, hessian_matrix_eigvals

    v = np.asarray(np.where(np.isfinite(vol), vol, 0.0), np.float32)
    best = np.zeros(v.shape, np.float32)
    for sg in sigmas:
        H = hessian_matrix(v, sigma=sg, order="rc", use_gaussian_derivatives=False)
        ev = hessian_matrix_eigvals(H)  # descending: ev[0] >= ev[1] >= ev[2]
        l1 = ev[0]
        other = np.maximum(np.abs(ev[1]), np.abs(ev[2]))
        best = np.maximum(best, (sg * sg) * np.clip(l1 - other, 0, None).astype(np.float32))
    thr = np.quantile(best, 1.0 - keep)
    m = gaussian_filter((best > thr).astype(np.float32), blur)
    sd = float(m.std())
    return ((m - m.mean()) / (sd if sd > 0 else 1.0))[None].astype(np.float32)


# ------------------------------------------------------------------- specimen mask


def specimen_mask(vol: NDArray, sigma: float = 3.0) -> NDArray[np.float32]:
    """1 where the volume holds specimen (local std above an Otsu threshold), else 0."""
    from skimage.filters import threshold_otsu

    v = np.asarray(np.where(np.isfinite(vol), vol, 0.0), np.float64)
    m = gaussian_filter(v, sigma)
    loc = np.sqrt(np.maximum(gaussian_filter(v * v, sigma) - m * m, 1e-12))
    lg = np.log(loc)
    return (lg > threshold_otsu(lg)).astype(np.float32)


# ------------------------------------------------------------------ patch-robust NCC


def patch_grid(tmpl: NDArray, n: int = 4, cap: float = 2.0):
    """In-plane n x n patches (full depth) and their weights (template patch variance,
    normalised to mean 1 and capped at `cap` x the median)."""
    ys = np.linspace(0, tmpl.shape[1], n + 1).astype(int)
    xs = np.linspace(0, tmpl.shape[2], n + 1).astype(int)
    sl = [(slice(None), slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1])) for i in range(n) for j in range(n)]
    w = np.array([float(np.var(tmpl[s])) for s in sl])
    w = np.minimum(w, cap * np.median(w))
    return sl, w / w.mean()


def patch_ncc(v: NDArray, tmpl: NDArray, m: NDArray, grid) -> float:
    """Weighted mean of per-patch NCC over the patches at least half inside the volume."""
    sl, w = grid
    vals, ws = [], []
    for s, wi in zip(sl, w):
        mm = m[s]
        if mm.mean() < 0.5:
            continue
        a, b = v[s][mm], tmpl[s][mm]
        a, b = a - a.mean(), b - b.mean()
        d = float(np.sqrt((a * a).sum() * (b * b).sum()))
        vals.append(float((a * b).sum() / d) if d > 0 else 0.0)
        ws.append(wi)
    if not vals:
        return 0.0
    return float(np.average(vals, weights=ws))


# ------------------------------------------------------------- multi-slab 2D evidence


def slab_map(low: NDArray, tmpl3d: NDArray, angle: float, flip_yx=(1, 1), n_slabs: int = 3,
             z_range: tuple[int, int] = (0, 50), z_step: int = 2, highpass_sigma: float = 10.0) -> dict:
    """2.5D evidence: the template (on the medium grid, at the prior scale) split into n_slabs
    depth slabs; at each start depth z0 the slabs are matched (2D masked NCC at the prior
    angle) to medium slabs of the same thickness and spacing, and the slab scores averaged.
    best_map = best over z0 per position; best_z0 = that z0."""
    from hackathon_alignment.align import coarse_search_2d
    from hackathon_alignment.channels import intensity

    nz = tmpl3d.shape[0]
    h = max(1, nz // n_slabs)
    tsl = [intensity(np.asarray(tmpl3d[j * h:(j + 1) * h], np.float32).mean(axis=0), highpass_sigma)
           for j in range(n_slabs)]
    cache: dict[int, NDArray] = {}

    def lmap(z: int, j: int):
        key = (z, j)
        if key not in cache:
            L = intensity(np.asarray(low[z:z + h], np.float32).mean(axis=0), highpass_sigma)
            cache[key] = coarse_search_2d(L, tsl[j], [angle], flip_yx=flip_yx)["best_map"]
        return cache[key]

    best, best_z = None, None
    z0s = list(range(z_range[0], max(z_range[0] + 1, z_range[1] - n_slabs * h + 1), z_step))
    for z0 in z0s:
        mz = np.mean([lmap(z0 + j * h, j) for j in range(n_slabs)], axis=0)
        if best is None:
            best, best_z = mz.copy(), np.full(mz.shape, z0, float)
        else:
            upd = np.nan_to_num(mz, nan=-np.inf) > np.nan_to_num(best, nan=-np.inf)
            best[upd], best_z[upd] = mz[upd], z0
    return {"best_map": best, "best_z0": best_z, "slab_thickness": h, "z0s": z0s}
