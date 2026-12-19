"""Multiscale registration: find where a higher-mag tomogram sits inside a lower-mag one.

Matrix convention (the same one ``compare.check_correlations_3d`` uses): the result is a
4x4 scipy "pull" matrix ``M`` in (z, y, x) voxel order that maps a voxel of the HIGHER-mag
volume to the matching voxel of the LOWER-mag volume::

    low_zyx = M[:3, :3] @ high_zyx + M[:3, 3]

so ``affine_transform(low, M, output_shape=high.shape)`` resamples the low-mag volume onto
the high-mag grid.

Pipeline (``align_volumes``):
1. Resample the high-mag volume onto the low-mag voxel grid (known pixel-size ratio).
2. Coarse 2D search: z-projections, masked normalised cross-correlation over all
   in-plane angles (a circular mask keeps every angle on equal footing).
3. Depth search: sweep the template through z at the coarse (y, x, angle).
4. 3D refinement: rotation (in-plane + 2 tilts), translation and relative scale,
   maximising NCC, coarse-to-fine in smoothing.
5. Quality: final NCC, peak-to-sidelobe ratio and angle contrast of the coarse search,
   and stability (spread of solutions from perturbed restarts, in low voxels / nm).
"""

from __future__ import annotations

import typing
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.ndimage import affine_transform, gaussian_filter
from scipy.optimize import minimize
from scipy.signal import fftconvolve

if typing.TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from os import PathLike

    from numpy.typing import NDArray


# --------------------------------------------------------------------------- geometry


def rot2d(theta_deg: float) -> NDArray[np.float64]:
    """2D rotation acting on (y, x) vectors."""
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s], [s, c]])


def rotation_zyx(rz: float, ry: float = 0.0, rx: float = 0.0) -> NDArray[np.float64]:
    """Rotation acting on (z, y, x) vectors, angles in degrees.

    rz: in-plane rotation (mixes y and x); ry: tilt about the y axis (mixes z and x);
    rx: tilt about the x axis (mixes z and y).
    """
    Rz = np.eye(3)
    Rz[1:, 1:] = rot2d(rz)
    a = np.deg2rad(ry)
    Ry = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    a = np.deg2rad(rx)
    Rx = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def homogeneous(A: NDArray, b: NDArray) -> NDArray[np.float64]:
    M = np.eye(4)
    M[:3, :3] = A
    M[:3, 3] = b
    return M


def box_corners(shape: Sequence[int]) -> NDArray[np.float64]:
    """The 8 corner voxels of a volume, as (8, 3) z, y, x coordinates."""
    s = np.asarray(shape, float) - 1
    return np.array([[z, y, x] for z in (0, s[0]) for y in (0, s[1]) for x in (0, s[2])])


def corner_distance(M1: NDArray, M2: NDArray, shape: Sequence[int]) -> float:
    """Largest distance (in low voxels) between where M1 and M2 put the corners of `shape`."""
    c = np.c_[box_corners(shape), np.ones(8)]
    return float(np.max(np.linalg.norm((c @ M1.T - c @ M2.T)[:, :3], axis=1)))


# ------------------------------------------------------------------- image helpers


def bandpass(img: NDArray, low_sigma: float, high_sigma: float | None) -> NDArray[np.float32]:
    """Difference of Gaussians: keeps structure between ~low_sigma and ~high_sigma voxels."""
    img = np.asarray(img, dtype=np.float32)
    out = gaussian_filter(img, low_sigma) if low_sigma > 0 else img.copy()
    if high_sigma:
        out -= gaussian_filter(img, high_sigma)
    return out


def standardize(img: NDArray) -> NDArray[np.float32]:
    img = np.asarray(img, dtype=np.float32)
    finite = np.isfinite(img)
    s = float(img[finite].std())
    return (img - float(img[finite].mean())) / (s if s > 0 else 1.0)


def ncc(a: NDArray, b: NDArray) -> float:
    a = a - a.mean()
    b = b - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else 0.0


def downsample(high: NDArray, scale_zyx: Sequence[float]) -> NDArray[np.float32]:
    """Resample onto a grid `scale` times coarser: ``out[p] = blurred_high[p / scale]``."""
    scale = np.asarray(scale_zyx, float)
    sigma = np.maximum((1.0 / scale - 1.0) / 2.0, 0.0)  # anti-aliasing
    blurred = gaussian_filter(np.asarray(high, dtype=np.float32), sigma)
    out_shape = tuple(int(np.floor((n - 1) * s)) + 1 for n, s in zip(high.shape, scale))
    return affine_transform(blurred, 1.0 / scale, output_shape=out_shape, order=1)


def _bin2d(img: NDArray, b: int) -> NDArray:
    if b == 1:
        return img
    h, w = (img.shape[0] // b) * b, (img.shape[1] // b) * b
    return img[:h, :w].reshape(h // b, b, w // b, b).mean(axis=(1, 3))


# ------------------------------------------------------------- 1. coarse 2D search


def _rotated_disc(tmpl2d: NDArray, R: NDArray, radius: int) -> tuple[NDArray, NDArray]:
    """Template rotated by R about its centre, on a (2r+1)^2 canvas, plus the disc mask."""
    c = (np.asarray(tmpl2d.shape, float) - 1) / 2
    c_out = np.array([radius, radius], float)
    Rinv = np.linalg.inv(R)
    D = 2 * radius + 1
    out = affine_transform(tmpl2d, Rinv, offset=c - Rinv @ c_out, output_shape=(D, D), order=1)
    yy, xx = np.mgrid[:D, :D]
    return out, (yy - radius) ** 2 + (xx - radius) ** 2 <= radius**2


def coarse_search_2d(
    low2d: NDArray,
    tmpl2d: NDArray,
    angles: Iterable[float],
    flip_yx: tuple[int, int] = (1, 1),
    n_peaks: int = 1,
) -> dict[str, typing.Any]:
    """Masked NCC of the rotated template over the image, for every angle.

    The template point p maps to ``rot2d(angle) @ diag(flip) @ (p - c) + center_yx``.
    With n_peaks > 1, "peaks" also lists the n_peaks best positions (best angle at each),
    at least one template radius apart, best first.
    """
    radius = int((min(tmpl2d.shape) - 1) // 2)
    D = 2 * radius + 1
    if low2d.shape[0] < D or low2d.shape[1] < D:
        raise ValueError(f"Low-mag image {low2d.shape} is smaller than the template disc {D}")
    _, mask = _rotated_disc(tmpl2d, np.eye(2), radius)
    n = float(mask.sum())
    img = np.asarray(low2d, dtype=np.float64)
    m = mask.astype(np.float64)[::-1, ::-1]
    s1 = fftconvolve(img, m, mode="valid")
    s2 = fftconvolve(img * img, m, mode="valid")
    var = np.maximum(s2 - s1 * s1 / n, 0.0)
    good = var > 1e-6 * var.max()
    sd = np.sqrt(np.where(good, var, 1.0))

    F = np.diag(np.asarray(flip_yx, float))
    best: dict[str, typing.Any] = {"score": -np.inf}
    angles = np.asarray(list(angles), float)
    per_angle = np.empty(len(angles))
    best_map = np.full(good.shape, -np.inf)  # best score over angles, per position
    best_ang = np.zeros(good.shape, int)
    for i, a in enumerate(angles):
        t, _ = _rotated_disc(tmpl2d, rot2d(a) @ F, radius)
        t = np.where(mask, t - t[mask].mean(), 0.0)
        cc = fftconvolve(img, t[::-1, ::-1], mode="valid") / (np.sqrt((t * t).sum()) * sd)
        cc[~good] = 0.0
        upd = cc > best_map
        best_map[upd], best_ang[upd] = cc[upd], i
        idx = np.unravel_index(int(np.argmax(cc)), cc.shape)
        per_angle[i] = cc[idx]
        if cc[idx] > best["score"]:
            best = {"score": float(cc[idx]), "angle": float(a), "idx": idx, "map": cc}

    # Peak-to-sidelobe ratio and runner-up peak, excluding a window around the peak
    cc, (iy, ix) = best["map"], best["idx"]
    r = max(3, radius // 3)
    keep = good.copy()
    keep[max(0, iy - r) : iy + r + 1, max(0, ix - r) : ix + r + 1] = False
    rest = cc[keep]
    psr = (best["score"] - rest.mean()) / (rest.std() + 1e-12) if rest.size else np.nan
    # Angle contrast: best score vs the best score >10 degrees away from the best angle
    dang = np.abs((angles - best["angle"] + 180) % 360 - 180)
    far = per_angle[dang > 10]

    peaks = []
    m = np.where(good, best_map, -np.inf)
    for _ in range(max(1, int(n_peaks))):
        py, px = np.unravel_index(int(np.argmax(m)), m.shape)
        if not np.isfinite(m[py, px]):
            break
        peaks.append({"score": float(m[py, px]), "angle": float(angles[best_ang[py, px]]),
                      "center_yx": np.array([py + radius, px + radius], float)})
        m[max(0, py - radius) : py + radius + 1, max(0, px - radius) : px + radius + 1] = -np.inf
    return {
        "peaks": peaks,
        "best_map": np.where(good, best_map, np.nan),  # best score over angles; index + radius = centre (y, x)
        "radius": radius,
        "angle": best["angle"],
        "center_yx": np.array([iy + radius, ix + radius], float),
        "score": best["score"],
        "psr": float(psr),
        "second_peak": float(rest.max()) if rest.size else np.nan,
        "angle_contrast": float(best["score"] - far.max()) if far.size else np.nan,
        "per_angle": per_angle,
        "angles": angles,
    }


# ---------------------------------------------------------- 2-3. depth + 3D refine


def _sample(vol: NDArray, A: NDArray, t: NDArray, c: NDArray, shape: Sequence[int]) -> NDArray:
    """vol sampled at A @ (p - c) + t for every voxel p of `shape` (NaN outside)."""
    return affine_transform(
        vol, A, offset=t - A @ c, output_shape=tuple(shape), order=1, cval=np.nan, prefilter=False
    )


def wedge_mask(shape: Sequence[int], max_tilt_deg: float = 55.0, soft_deg: float = 6.0) -> NDArray[np.float32]:
    """Weight in rfftn space: 1 where a +-max_tilt tilt series about y measured Fourier space,
    0 inside the missing wedge (the cone around kz in the kz-kx plane), with a soft edge.
    Both magnifications are tilted about y over a similar range (measured: power falls off
    past ~50-60 deg from kx at 11 A and 40 A), so after resampling one weight serves both."""
    kz = np.fft.fftfreq(shape[0])[:, None, None]
    kx = np.fft.rfftfreq(shape[2])[None, None, :]
    ang = np.degrees(np.arctan2(np.abs(kz), np.abs(kx)))  # 0 = along kx, 90 = along kz
    w = np.clip((max_tilt_deg + soft_deg / 2 - ang) / soft_deg, 0.0, 1.0)
    return np.broadcast_to(w, (shape[0], shape[1], shape[2] // 2 + 1)).astype(np.float32)


def wedge_filter(vol: NDArray, W: NDArray) -> NDArray[np.float32]:
    """Keep only the Fourier components inside the measured region W (see wedge_mask)."""
    return np.fft.irfftn(np.fft.rfftn(vol) * W, s=vol.shape, axes=(0, 1, 2)).astype(np.float32)


def _sample_w(vol: NDArray, A: NDArray, t: NDArray, c: NDArray, shape: Sequence[int], W: NDArray | None = None) -> NDArray:
    """_sample, then restricted to the commonly measured Fourier region W (NaN outside vol)."""
    v = _sample(vol, A, t, c, shape)
    if W is None:
        return v
    m = np.isfinite(v)
    out = wedge_filter(np.where(m, v, 0.0), W)  # volumes are standardised, so 0 = mean
    out[~m] = np.nan
    return out


def _nudge(rng: np.random.Generator) -> NDArray[np.float64]:
    """Random start offset: rotation +-3 deg, tilts +-2 deg, shifts +-2 voxels, scale +-2 %."""
    return np.r_[rng.uniform(-3, 3), rng.uniform(-2, 2, 2), rng.uniform(-2, 2, 3), rng.uniform(-2, 2)]


_GRAD_CACHE: dict[int, tuple] = {}


def _grad(vol: NDArray) -> NDArray:
    return np.stack(np.gradient(np.asarray(vol, np.float64)))


def ngf_similarity(v: NDArray, tmpl: NDArray, valid: NDArray, eta: float = 0.5) -> float:
    """Normalised gradient field agreement (Haber & Modersitzki 2006), in [0, 1]:

    s = mean_p (grad v . grad t)^2 / ((|grad v|^2 + eps_v^2)(|grad t|^2 + eps_t^2)),
    eps^2 = eta * mean |grad|^2, so weak (noise) gradients count less. Only edge orientation
    matters, not brightness or contrast sign. Its off-target level is not fixed (shared
    anisotropy of the two volumes, e.g. from the tilt geometry, raises it), so it is used in
    units of its own off-target spread (see ``_calibrate``).
    """
    key = id(tmpl)
    if key not in _GRAD_CACHE or _GRAD_CACHE[key][0] is not tmpl:
        _GRAD_CACHE.clear()
        _GRAD_CACHE[key] = (tmpl, _grad(tmpl))
    gt = _GRAD_CACHE[key][1]
    gv = _grad(np.where(np.isfinite(v), v, 0.0))
    gt2, gv2 = (gt**2).sum(0)[valid], (gv**2).sum(0)[valid]
    if gt2.size == 0:
        return 0.0
    dot = (gt * gv).sum(0)[valid]
    return float(np.mean(dot**2 / ((gv2 + eta * gv2.mean() + 1e-12) * (gt2 + eta * gt2.mean() + 1e-12))))


def _pad_terms(s: float, g: float, tmpl: NDArray, m: NDArray, lam: float = 1.0) -> tuple[float, float]:
    """NCC and NGF with the part of the template outside the volume counted as no match, with
    weight lam (1 = full, 0 = ignored): NCC * sqrt(E_in / (E_in + lam E_out)) with E the template
    energy, NGF * f / (f + lam (1 - f)) with f the fraction inside."""
    lam = float(lam)
    e_in = float((tmpl[m] ** 2).sum())
    e_out = float((tmpl[~m] ** 2).sum())
    f = float(m.mean())
    s2 = s * float(np.sqrt(e_in / (e_in + lam * e_out))) if e_in + lam * e_out > 0 else s
    g2 = g * f / (f + lam * (1 - f)) if f + lam * (1 - f) > 0 else g
    return s2, g2


def _ext_terms(v: NDArray, m: NDArray, tmpl: NDArray, A: NDArray, t: NDArray, c: NDArray,
               ext: dict | None) -> tuple[float, float | None, NDArray]:
    """Optional extras of the depth-bottleneck variants (see depth_ideas), at one pose:
    the NCC (patch-robust if ext["patch"]), the 3D MIND agreement (if ext["mind"]) and the mask
    of voxels that count as inside for the outside penalty (minus template specimen voxels that
    land on medium non-specimen, if ext["spec"])."""
    from hackathon_alignment.depth_ideas import patch_ncc

    ext = ext or {}
    s = patch_ncc(v, tmpl, m, ext["patch"]) if "patch" in ext else ncc(v[m], tmpl[m])
    mi = None
    if "mind" in ext:
        lch, tch = ext["mind"]
        vals = []
        for lc, tc in zip(lch, tch):
            vc = _sample(lc, A, t, c, tmpl.shape)
            mc = np.isfinite(vc) & m
            if mc.mean() > 0.2:
                vals.append(ncc(vc[mc], tc[mc]))
        mi = float(np.mean(vals)) if vals else 0.0
    m_in = m
    if "spec" in ext:
        lspec, tspec = ext["spec"]
        ls = _sample(lspec, A, t, c, tmpl.shape)
        m_in = m & ~(tspec & (np.nan_to_num(ls, nan=0.0) < 0.5))
    return s, mi, m_in


def score_terms(vol: NDArray, tmpl: NDArray, A: NDArray, t: NDArray, c: NDArray,
                W: NDArray | None = None, pad: bool = False, ext: dict | None = None) -> dict[str, float]:
    """NCC and NGF separately at one pose (W: optional common-wedge weight, see wedge_mask).
    pad: count template voxels outside the volume as no match (see _pad_terms).
    ext: optional variant extras (see _ext_terms); adds "mind" when ext["mind"] is set."""
    from scipy.ndimage import binary_erosion

    v = _sample_w(vol, A, t, c, tmpl.shape, W)
    m = np.isfinite(v)
    if m.mean() < 0.3:
        return {"ncc": float("nan"), "ngf": float("nan"), "mind": float("nan")}
    s, mi, m_in = _ext_terms(v, m, tmpl, A, t, c, ext)
    g = ngf_similarity(v, tmpl, binary_erosion(m, iterations=1))
    if pad:
        s, g = _pad_terms(s, g, tmpl, m_in, pad)
        if mi is not None:
            mi = _pad_terms(0.0, mi, tmpl, m_in, pad)[1]
    return {"ncc": s, "ngf": g, "mind": mi}


def _calibrate(vol, tmpl, A, t, c, weight, rng, n: int = 16, rmin: float = 6.0, rmax: float = 20.0, W=None,
               pad: float = 0.0, ext: dict | None = None, mind_weight: float = 0.0):
    """Off-target mean and spread of NCC and NGF (poses shifted rmin-rmax voxels in-plane).

    Returns the objective spec (w, mu_ncc, sd_ncc, mu_ngf, sd_ngf): the 3D objective is then
    (1 - w) z_ncc + w z_ngf, both terms in units of their own off-target spread, like the 2D
    evidence fusion. With ext["mind"] and mind_weight > 0 the spec gains (w_mind, mu_mind,
    sd_mind) and the objective a third term w_mind z_mind.
    """
    ext = {k: v for k, v in (ext or {}).items() if k != "joint"}
    vals = []
    for _ in range(4 * n):
        if len(vals) >= n:
            break
        r, phi = rng.uniform(rmin, rmax), rng.uniform(0, 2 * np.pi)
        tt = score_terms(vol, tmpl, A, t + np.array([0.0, r * np.sin(phi), r * np.cos(phi)]), c, W, pad, ext)
        if np.isfinite(tt["ncc"]):
            vals.append((tt["ncc"], tt["ngf"], tt["mind"] if tt["mind"] is not None else 0.0))
    v = np.asarray(vals)
    spec = (weight, v[:, 0].mean(), v[:, 0].std() + 1e-6, v[:, 1].mean(), v[:, 1].std() + 1e-6)
    if "mind" in ext and mind_weight > 0:
        spec += (mind_weight, v[:, 2].mean(), v[:, 2].std() + 1e-6)
    return spec


def _score(vol: NDArray, tmpl: NDArray, A: NDArray, t: NDArray, c: NDArray, min_overlap: float = 0.6,
           obj: tuple | None = None, W: NDArray | None = None, pad: bool = False, ext: dict | None = None) -> float:
    """3D objective: NCC, or with obj = (w, mu_n, sd_n, mu_g, sd_g) the z-scored mix
    (1 - w) (NCC - mu_n) / sd_n + w (NGF - mu_g) / sd_g.

    pad=False: scored over the overlap only, and boxes more than 1 - min_overlap outside the
    volume are rejected. pad=True: the part outside counts as no match (_pad_terms), so hanging
    out of the volume costs score instead of dropping the worst-matching voxels; only boxes
    almost entirely outside (< 20% inside) are rejected.

    ext: optional variant extras (see _ext_terms); ext["joint"] = [(tmpl_k, obj_k), ...] other
    reconstructions of the same tomogram, scored at the same pose and averaged with this one."""
    from scipy.ndimage import binary_erosion

    if ext and "joint" in ext:
        own = {k: v for k, v in ext.items() if k != "joint"}
        vals = [_score(vol, tmpl, A, t, c, min_overlap, obj, W, pad, own)]
        vals += [_score(vol, tk, A, t, c, min_overlap, ok if obj is not None else None, W, pad, own)
                 for tk, ok in ext["joint"]]
        return float(np.mean(vals))
    v = _sample_w(vol, A, t, c, tmpl.shape, W)
    m = np.isfinite(v)
    frac = float(m.mean())
    if frac < (0.2 if pad else min_overlap):
        # worse than any real score, but still slopes inwards
        return (-1.0 if obj is None else -100.0) + frac
    s, mi, m_in = _ext_terms(v, m, tmpl, A, t, c, ext)
    g = ngf_similarity(v, tmpl, binary_erosion(m, iterations=1)) if obj is not None else 0.0
    if pad:
        s, g = _pad_terms(s, g, tmpl, m_in, pad)
        if mi is not None:
            mi = _pad_terms(0.0, mi, tmpl, m_in, pad)[1]
    if obj is None:
        return s
    w, mn, sn, mg, sg = obj[:5]
    J = (1.0 - w) * (s - mn) / sn + w * (g - mg) / sg
    if len(obj) > 5 and mi is not None:
        wm, mm, sm = obj[5:8]
        J += wm * (mi - mm) / sm
    return J


def _At(x: NDArray, F: NDArray, t0: NDArray) -> tuple[NDArray, NDArray]:
    """Parameters [rz, ry, rx (deg), dz, dy, dx (voxels), scale change (%)] -> (A, t)."""
    A = np.exp(x[6] / 100.0) * rotation_zyx(x[0], x[1], x[2]) @ F
    return A, t0 + x[3:6]


def _refine(vol, tmpl, c, x0, F, t0, bounds, obj: tuple | None = None, W=None, pad: bool = False,
            ext: dict | None = None) -> tuple[NDArray, float]:
    res = minimize(
        lambda x: -_score(vol, tmpl, *_At(x, F, t0), c, obj=obj, W=W, pad=pad, ext=ext),
        x0,
        method="Powell",
        bounds=bounds,
        options={"xtol": 1e-3, "ftol": 1e-7, "maxfev": 6000},
    )
    return res.x, -float(res.fun)


# --------------------------------------------------------------------- main entry


@dataclass
class AlignmentResult:
    matrix: NDArray[np.float64]  # 4x4, high-mag voxel -> low-mag voxel (z, y, x)
    ncc: float  # final 3D NCC on the low-mag grid (bandpassed)
    in_plane_angle_deg: float
    tilt_y_deg: float
    tilt_x_deg: float
    relative_scale: float  # fitted scale / pixel-size ratio
    flip: tuple[int, int, int]
    coarse_score: float
    coarse_psr: float
    coarse_angle_contrast: float
    stability_median_vox: float
    stability_max_vox: float
    converged_fraction: float
    low_voxel_size_nm: float | None = None
    extra: dict = field(default_factory=dict)

    @property
    def stability_median_nm(self) -> float | None:
        return None if self.low_voxel_size_nm is None else self.stability_median_vox * self.low_voxel_size_nm

    def to_dict(self) -> dict:
        d = asdict(self)
        d["matrix"] = self.matrix.tolist()
        d["stability_median_nm"] = self.stability_median_nm
        d["extra"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in self.extra.items()}
        return d


def align_volumes(
    low: NDArray,
    high: NDArray,
    scale_zyx: float | Sequence[float],
    *,
    angles: Iterable[float] = np.arange(0.0, 360.0, 2.0),
    flips: Sequence[tuple[int, int, int]] = ((1, 1, 1),),
    coarse_bin: int = 1,
    smoothing: Sequence[float] = (2.0, 1.0),
    highpass_sigma: float = 10.0,
    n_restarts: int = 6,
    low_voxel_size_nm: float | None = None,
    seed: int = 0,
    verbose: bool = True,
) -> AlignmentResult:
    """Register `high` (higher mag) into `low` (lower mag).

    scale_zyx: high voxel size / low voxel size (per axis or one number), e.g. 11/40.
    flips: handedness options to try, as (z, y, x) signs; e.g. add (-1, 1, 1) to also
        test a z-flipped reconstruction. The best-scoring one is kept.
    """
    log = print if verbose else (lambda *a, **k: None)
    scale = np.broadcast_to(np.asarray(scale_zyx, float), (3,)).copy()
    rng = np.random.default_rng(seed)

    tmpl_raw = downsample(high, scale)  # high on the low grid: tmpl voxel p = high voxel p/scale
    c = (np.asarray(tmpl_raw.shape, float) - 1) / 2
    log(f"high {high.shape} -> template {tmpl_raw.shape} on low grid {low.shape}")

    # ---- 1. coarse 2D search on z-projections
    low2d = standardize(bandpass(np.asarray(low, np.float32).sum(axis=0), 1.0, highpass_sigma))
    tmpl2d = standardize(bandpass(tmpl_raw.sum(axis=0), 1.0, highpass_sigma))
    b = int(coarse_bin)

    best = None
    for flip in flips:
        F = np.diag(np.asarray(flip, float))
        cs = coarse_search_2d(_bin2d(low2d, b), _bin2d(tmpl2d, b), angles, flip_yx=flip[1:])
        cyx = cs["center_yx"] * b + (b - 1) / 2
        log(f"[flip {flip}] coarse: angle {cs['angle']:.0f} deg, centre (y,x) {cyx.round(1)}, "
            f"NCC {cs['score']:.3f}, PSR {cs['psr']:.1f}, angle contrast {cs['angle_contrast']:.3f}")

        # crop low around the coarse hit (full z), so 3D work stays small
        half = int(np.ceil(np.hypot(*tmpl_raw.shape[1:]) / 2)) + 8
        y0, x0 = (max(0, int(v) - half) for v in cyx)
        y1, x1 = (min(n, int(v) + half + 1) for v, n in zip(cyx, low.shape[1:]))
        crop_raw = np.asarray(low[:, y0:y1, x0:x1], np.float32)
        origin = np.array([0.0, y0, x0])

        levels = []
        for sm in smoothing:
            levels.append((standardize(bandpass(crop_raw, sm, highpass_sigma)),
                           standardize(bandpass(tmpl_raw, sm, highpass_sigma))))

        # ---- 2. depth sweep at the coarse in-plane solution
        vol, tm = levels[0]
        A0 = rotation_zyx(cs["angle"]) @ F
        zs = np.arange(0, vol.shape[0], 1.0)
        zscores = [_score(vol, tm, A0, np.array([z, *(cyx - origin[1:])]), c) for z in zs]
        z_best = zs[int(np.argmax(zscores))]
        t0 = np.array([z_best, *(cyx - origin[1:])])
        log(f"  depth sweep: z = {z_best:.0f} (NCC {max(zscores):.3f})")

        # ---- 3. 3D refinement, coarse to fine
        x = np.array([cs["angle"], 0, 0, 0, 0, 0, 0], float)
        bounds = [(cs["angle"] - 8, cs["angle"] + 8), (-15, 15), (-15, 15),
                  (-10, 10), (-10, 10), (-10, 10), (-15, 15)]
        for vol, tm in levels:
            x, score = _refine(vol, tm, c, x, F, t0, bounds)
        log(f"  refined: angles {x[:3].round(2)}, shift {x[3:6].round(2)}, "
            f"scale {np.exp(x[6] / 100):.4f}, NCC {score:.3f}")
        if best is None or score > best["score"]:
            best = dict(score=score, x=x, F=F, flip=tuple(int(v) for v in flip), cs=cs,
                        t0=t0, origin=origin, levels=levels, bounds=bounds)

    # ---- 4. full-resolution matrix
    A, t = _At(best["x"], best["F"], best["t0"])
    M_ds = homogeneous(A, t + best["origin"] - A @ c)  # template voxel -> low voxel
    M = M_ds @ np.diag([*scale, 1.0])  # high voxel -> low voxel

    # ---- 5. stability: restart the fine refinement from perturbed starting points
    vol, tm = best["levels"][-1]
    dists = _stability(vol, tm, c, best["x"], best["F"], best["t0"], best["bounds"], n_restarts, rng)
    log(f"  stability over {n_restarts} restarts: median {np.median(dists):.2f} vox, "
        f"max {np.max(dists):.2f} vox")

    cs = best["cs"]
    return AlignmentResult(
        matrix=M,
        ncc=best["score"],
        in_plane_angle_deg=float(best["x"][0] % 360),
        tilt_y_deg=float(best["x"][1]),
        tilt_x_deg=float(best["x"][2]),
        relative_scale=float(np.exp(best["x"][6] / 100)),
        flip=best["flip"],
        coarse_score=cs["score"],
        coarse_psr=cs["psr"],
        coarse_angle_contrast=cs["angle_contrast"],
        stability_median_vox=float(np.median(dists)),
        stability_max_vox=float(np.max(dists)),
        converged_fraction=float(np.mean(dists < 1.0)),
        low_voxel_size_nm=low_voxel_size_nm,
        extra={"restart_distances_vox": dists, "angle_profile": cs["per_angle"], "angles": cs["angles"]},
    )


def _stability(vol, tm, c, x, F, t0, bounds, n_restarts, rng, obj: tuple | None = None, W=None,
               levels: Sequence[tuple] | None = None, pad: bool = False, ext: dict | None = None) -> NDArray[np.float64]:
    """Corner distances (low voxels) between the solution and refinements from perturbed starts.

    levels: [(vol, tm, obj, ext), ...] coarse to fine. If given, each restart runs through the same
    coarse-to-fine schedule as the main fit; otherwise it is refined at (vol, tm) only."""
    A, t = _At(x, F, t0)
    lo, hi = [b[0] for b in bounds], [b[1] for b in bounds]
    dists = []
    for _ in range(n_restarts):
        xr = np.clip(x + _nudge(rng), lo, hi)
        for v_l, tm_l, obj_l, ext_l in (levels or [(vol, tm, obj, ext)]):
            xr, _ = _refine(v_l, tm_l, c, xr, F, t0, bounds, obj_l, W, pad, ext_l)
        Ar, tr = _At(xr, F, t0)
        dists.append(corner_distance(homogeneous(Ar, tr - Ar @ c), homogeneous(A, t - A @ c), tm.shape))
    return np.asarray(dists) if dists else np.array([np.nan])


# ------------------------------------------------- joint fit: shared parameters


def shared_parameters(
    results: dict[str, dict],
    *,
    exclude: str | None = None,
    max_stability_vox: float = 1.0,
    min_converged: float = 0.75,
    angle_tol_deg: float = 3.0,
    scale_tol: float = 0.02,
) -> dict[str, typing.Any]:
    """Rotation, tilt and scale shared by all tomograms of one acquisition (same microscope
    settings), estimated as the median over the confident independent fits.

    results: name -> AlignmentResult.to_dict() of free (independent) fits.
    exclude: leave this tomogram out (for an unbiased leave-one-out prior).
    A fit counts as confident if its restarts agree (stability, convergence); fits whose
    angle or scale then disagree with the median are dropped as outliers.
    """
    keep = {n: r for n, r in results.items()
            if n != exclude and r["stability_median_vox"] <= max_stability_vox
            and r["converged_fraction"] >= min_converged}
    if not keep:
        raise ValueError("no confident fits to estimate shared parameters from")
    ref = next(iter(keep.values()))["in_plane_angle_deg"]

    def unwrap(a):  # angles near ref, so the median is not split by the 0/360 wrap
        return (a - ref + 180) % 360 - 180 + ref

    ang = {n: unwrap(r["in_plane_angle_deg"]) for n, r in keep.items()}
    sc = {n: r["relative_scale"] for n, r in keep.items()}
    a_med, s_med = np.median(list(ang.values())), np.median(list(sc.values()))
    used = [n for n in keep if abs(ang[n] - a_med) <= angle_tol_deg and abs(sc[n] / s_med - 1) <= scale_tol]
    pick = lambda key: np.array([keep[n][key] for n in used], float)  # noqa: E731
    a = np.array([ang[n] for n in used])
    return {
        "angle": float(np.median(a) % 360),
        "tilt_y": float(np.median(pick("tilt_y_deg"))),
        "tilt_x": float(np.median(pick("tilt_x_deg"))),
        "rel_scale": float(np.median(pick("relative_scale"))),
        "angle_sd": float(a.std()),
        "tilt_y_sd": float(pick("tilt_y_deg").std()),
        "tilt_x_sd": float(pick("tilt_x_deg").std()),
        "rel_scale_sd": float(pick("relative_scale").std()),
        "used": used,
        "rejected_as_outliers": [n for n in keep if n not in used],
    }


def align_volumes_constrained(
    low: NDArray,
    high: NDArray,
    scale_zyx: float | Sequence[float],
    prior: dict[str, float],
    *,
    angle_halfwidth: float = 3.0,
    angle_step: float = 0.5,
    tilt_halfwidth: float = 4.0,
    scale_halfwidth_pct: float = 1.5,
    n_candidates: int = 6,
    n_finalists: int = 2,
    flip: tuple[int, int, int] = (1, 1, 1),
    smoothing: Sequence[float] = (2.0, 1.0),
    highpass_sigma: float = 10.0,
    n_restarts: int = 4,
    low_voxel_size_nm: float | None = None,
    seed: int = 0,
    verbose: bool = True,
    evidence: str = "intensity",
    slab: tuple[int, int] | None = None,
    polish_shift: float = 3.0,
    occupied_yx: Sequence[Sequence[float]] = (),
    max_overlap: float = 0.25,
    channels: Sequence[str] = ("intensity", "membrane"),
    ngf_weight: float = 0.0,
    wedge_tilt: float | None = None,
    n_starts: int = 1,
    restart_continuation: bool = False,
    outside_penalty: bool | float = 0.5,
    learned_model=None,
    spectral_match: bool = False,
    mind3d_weight: float = 0.0,
    membrane3d_weight: float = 0.0,
    specimen: bool = False,
    patch: bool = True,
    extra_highs: Sequence[NDArray] = (),
) -> AlignmentResult:
    """Register `high` into `low` with rotation and scale held near shared values.

    prior: {"angle", "tilt_y", "tilt_x", "rel_scale"} (e.g. from shared_parameters).
    Rotation/scale are only allowed to move within the half-widths, so the problem is
    mostly a position search. Several candidate positions from the 2D search are refined
    in 3D; ``extra["candidate_margin"]`` is the NCC gap between the best and the runner-up
    (small margin = ambiguous position).

    evidence="fused": the position is chosen from the 2D evidence instead (intensity +
    membrane channels on the low-mag `slab` z range, fused as z-scores); 3D refinement then
    only polishes it (in-plane shift limited to +-polish_shift voxels; depth, angles, scale
    free within bounds). ``candidate_margin`` is then the z-score gap between the best and
    the runner-up position (``extra["margin_units"] == "z"``).

    occupied_yx (fused only): centres (low-mag y, x) of tomograms already placed with
    confidence. Positions whose footprint would overlap one of them by more than
    `max_overlap` (fraction of the area) are excluded: an area is not imaged twice at high
    magnification, because the first exposure damages it.

    channels (fused only): which 2D evidence channels to fuse (see channels.CHANNELS; "mind"
    is the MIND descriptor). ngf_weight: weight w of normalised gradient fields in the 3D
    objective, (1 - w) z_NCC + w z_NGF, each term in units of its off-target spread for this
    tomogram (0 = plain NCC). The reported ``ncc`` is always plain NCC.

    wedge_tilt: if set (deg), the 3D score compares both volumes only on the Fourier region a
    +-wedge_tilt tilt series about y measures (see wedge_mask), so missing-wedge artefacts in
    either volume do not count. n_starts > 1: the coarse 3D refinement of each candidate is
    started from that many points (the first unperturbed, the rest nudged as in the stability
    test) and the best is kept. restart_continuation: stability restarts run through the same
    coarse-to-fine schedule as the main fit instead of starting at the finest level.

    outside_penalty: the part of the box outside the medium volume counts as no match (in the
    depth scan, the refinement and the calibration) instead of being left out of the score.
    Without it a box may hang up to 40% out of the volume and the dropped voxels cannot count
    against it, which favours shallow placements at the top of the volume. A number in (0, 1)
    counts the outside part with that weight (partial penalty); True = 1, False = 0. Default 0.5:
    the only setting that passed the benchmark and cross-reconstruction checks
    (results/improvements, run 49942416591).

    learned_model: a learned.PairModel; needed when channels include "learned" (the learned
    feature correlation map is then fused with the other channels' maps).

    patch (default True, part of the final pipeline): the NCC in the 3D objective is patch-robust -
    a weighted mean of the NCC of 4 x 4 in-plane patches, weights from each template patch's
    structure capped at 2x the median (depth_ideas.patch_ncc), so empty or badly reconstructed
    patches count less and no patch dominates. Adopted after run 50077335503: worst reliable
    cross-reconstruction 3.78 -> 1.77 nm, ts_010 45 -> 5.9 nm, benchmark unchanged.

    Other depth-bottleneck variants (see depth_ideas; all off in the final pipeline):
    channels may include "slab" (multi-slab 2.5D evidence); spectral_match: filter the template
    with the fitted medium-mag transfer (blur, missing wedge) before the 3D fit; mind3d_weight:
    add w z_MIND3D to the 3D objective; membrane3d_weight: add w z of the 3D membrane-surface
    match (depth_ideas.membrane3d; same slot as MIND, so not both); specimen: template specimen voxels that land on medium
    non-specimen count as outside; extra_highs: other
    reconstructions of the same tomogram (same shape), scored at the same pose and averaged
    (joint registration across reconstructions). The reported NCC/NGF stay plain.
    """
    from hackathon_alignment import depth_ideas as di

    outside_penalty = float(outside_penalty)
    log = print if verbose else (lambda *a, **k: None)
    scale = np.broadcast_to(np.asarray(scale_zyx, float), (3,)).copy()
    rng = np.random.default_rng(seed)
    F = np.diag(np.asarray(flip, float))

    tmpl_raw = downsample(high, scale)
    c = (np.asarray(tmpl_raw.shape, float) - 1) / 2
    low2d = standardize(bandpass(np.asarray(low, np.float32).sum(axis=0), 1.0, highpass_sigma))
    tmpl2d = standardize(bandpass(tmpl_raw.sum(axis=0), 1.0, highpass_sigma))

    a0, ty, tx = prior["angle"], prior["tilt_y"], prior["tilt_x"]
    s0 = 100.0 * np.log(prior["rel_scale"])
    angles = a0 + np.arange(-angle_halfwidth, angle_halfwidth + 1e-9, angle_step)
    shift_yx = 10.0
    if evidence == "fused":
        from hackathon_alignment.channels import CHANNELS, channel_map, fuse, project

        L = project(low, slab)
        t2d = project(downsample(high, scale * prior["rel_scale"]))  # 2D template at the prior scale
        chm = {ch: channel_map(CHANNELS[ch](L, highpass_sigma=highpass_sigma),
                               CHANNELS[ch](t2d, highpass_sigma=highpass_sigma), angles, flip_yx=flip[1:])
               for ch in channels if ch not in ("learned", "slab")}
        maps = [cm["best_map"] for cm in chm.values()]
        r = next(iter(chm.values()))["radius"]
        if "learned" in channels:
            from hackathon_alignment.learned import learned_score_map, prep

            if learned_model is None:
                raise ValueError('channel "learned" needs learned_model')
            t2l = t2d[::int(flip[1]), ::int(flip[2])]  # diag(flip) about the template centre
            lmap, lr = learned_score_map(learned_model, prep(L, highpass_sigma), prep(t2l, highpass_sigma), angles)
            if lmap.shape != maps[0].shape or lr != r:
                raise ValueError(f"learned map {lmap.shape}/{lr} does not match {maps[0].shape}/{r}")
            maps.append(lmap)
        slab_info = None
        if "slab" in channels:
            sm_ = di.slab_map(low, downsample(high, scale * prior["rel_scale"]), a0, flip_yx=flip[1:],
                              z_range=tuple(slab) if slab else (0, low.shape[0]), highpass_sigma=highpass_sigma)
            if sm_["best_map"].shape != maps[0].shape:
                raise ValueError(f"slab map {sm_['best_map'].shape} does not match {maps[0].shape}")
            maps.append(sm_["best_map"])
            slab_info = sm_
        fmap = fuse(maps)
        z = np.where(np.isfinite(fmap), fmap, -np.inf)
        if len(occupied_yx):
            side = float(t2d.shape[1])  # footprint side, low-mag px
            cy, cx = np.indices(z.shape)[0] + r, np.indices(z.shape)[1] + r
            for oy, ox in occupied_yx:
                ov = np.clip(1 - np.abs(cy - oy) / side, 0, 1) * np.clip(1 - np.abs(cx - ox) / side, 0, 1)
                z[ov > max_overlap] = -np.inf
        ev = []
        for _ in range(max(2, n_candidates)):
            iy, ix = np.unravel_index(int(np.argmax(z)), z.shape)
            if not np.isfinite(z[iy, ix]):
                break
            ev.append({"score": float(z[iy, ix]), "angle": a0, "center_yx": np.array([iy + r, ix + r], float)})
            z[max(0, iy - r):iy + r + 1, max(0, ix - r):ix + r + 1] = -np.inf
        ev_margin = ev[0]["score"] - ev[1]["score"] if len(ev) > 1 else float("nan")
        if slab_info is not None:
            iy, ix = (ev[0]["center_yx"] - r).astype(int)
            slab_info = {"best_z0_at_winner": float(slab_info["best_z0"][iy, ix]),
                         "slab_thickness": slab_info["slab_thickness"]}
        cs = {"peaks": ev[:1], "psr": float("nan")}  # only the evidence winner goes to 3D
        shift_yx, n_finalists = polish_shift, 1
        log(f"fused evidence: best (y,x) {ev[0]['center_yx'].round(0)} z {ev[0]['score']:.1f}, "
            f"runner-up {ev[1]['center_yx'].round(0) if len(ev) > 1 else None} margin {ev_margin:.1f}")
    elif evidence == "intensity":
        cs = coarse_search_2d(low2d, tmpl2d, angles, flip_yx=flip[1:], n_peaks=n_candidates)
    else:
        raise ValueError(f"unknown evidence {evidence!r}")
    log(f"constrained: prior angle {a0:.2f}, tilts ({ty:.2f}, {tx:.2f}), scale {prior['rel_scale']:.4f}; "
        f"{len(cs['peaks'])} candidate positions, PSR {cs['psr']:.1f}")

    bounds = [(a0 - angle_halfwidth, a0 + angle_halfwidth), (ty - tilt_halfwidth, ty + tilt_halfwidth),
              (tx - tilt_halfwidth, tx + tilt_halfwidth), (-10, 10), (-shift_yx, shift_yx), (-shift_yx, shift_yx),
              (s0 - scale_halfwidth_pct, s0 + scale_halfwidth_pct)]
    W = wedge_mask(tmpl_raw.shape, wedge_tilt) if wedge_tilt else None
    tmpl_fit = tmpl_raw
    tmpl_extra = [downsample(h, scale) for h in extra_highs]
    transfer = None
    if spectral_match:  # physics forward model, fitted on the medium around the leading candidate
        cy, cx = (int(v) for v in cs["peaks"][0]["center_yx"])
        hh = int(np.ceil(np.hypot(*tmpl_raw.shape[1:]) / 2))
        z0_, z1_ = (slab if slab else (0, low.shape[0]))
        region = np.asarray(low[z0_:z1_, max(0, cy - hh):cy + hh + 1, max(0, cx - hh):cx + hh + 1], np.float32)
        transfer = di.fit_transfer(tmpl_raw, region)
        log(f"  transfer fit: blur xy {transfer['sxy']:.2f} vox, z {transfer['sz']:.2f} vox, "
            f"wedge {transfer['tilt']}, cost {transfer['cost']:.3f}")
        tmpl_fit = di.apply_transfer(tmpl_raw, transfer)
        tmpl_extra = [di.apply_transfer(t_, transfer) for t_ in tmpl_extra]
    tm_levels = [standardize(bandpass(tmpl_fit, sm, highpass_sigma)) for sm in smoothing]
    tmx_levels = [[standardize(bandpass(t_, sm, highpass_sigma)) for sm in smoothing] for t_ in tmpl_extra]
    if W is not None:
        tm_levels = [standardize(wedge_filter(tm, W)) for tm in tm_levels]
    if mind3d_weight > 0 and membrane3d_weight > 0:
        raise ValueError("mind3d_weight and membrane3d_weight share one slot; use one")
    chan3d = di.membrane3d if membrane3d_weight > 0 else di.mind3d
    if membrane3d_weight > 0:
        mind3d_weight = membrane3d_weight
    t_mind = [chan3d(tm) for tm in tm_levels] if mind3d_weight > 0 else None
    t_spec = [di.specimen_mask(tm) > 0.5 for tm in tm_levels] if specimen else None
    t_grid = [di.patch_grid(tm) for tm in tm_levels] if patch else None

    def mk_ext(vol_l, li, A=None, t=None, calibrate=False):
        e = {}
        if t_mind is not None:
            e["mind"] = (chan3d(vol_l), t_mind[li])
        if t_spec is not None:
            e["spec"] = (di.specimen_mask(vol_l), t_spec[li])
        if t_grid is not None:
            e["patch"] = t_grid[li]
        if tmx_levels:
            e["joint"] = [(tx[li], _calibrate(vol_l, tx[li], A, t, c, ngf_weight, rng, W=W, pad=outside_penalty)
                           if calibrate and ngf_weight > 0 else None) for tx in tmx_levels]
        return e or None

    def with_joint(e, vol_l, li, A, t):  # calibrated joint terms once the pose is known
        if not tmx_levels:
            return e
        e = dict(e or {})
        e["joint"] = mk_ext(vol_l, li, A, t, calibrate=True)["joint"]
        return e
    lo_b, hi_b = [b[0] for b in bounds], [b[1] for b in bounds]
    half = int(np.ceil(np.hypot(*tmpl_raw.shape[1:]) / 2)) + 8

    cands = []
    for pk in cs["peaks"]:
        cyx = pk["center_yx"]
        y0, x0 = (max(0, int(v) - half) for v in cyx)
        y1, x1 = (min(n, int(v) + half + 1) for v, n in zip(cyx, low.shape[1:]))
        crop = np.asarray(low[:, y0:y1, x0:x1], np.float32)
        origin = np.array([0.0, y0, x0])
        vol0 = standardize(bandpass(crop, smoothing[0], highpass_sigma))
        x = np.array([pk["angle"], ty, tx, 0, 0, 0, s0], float)
        A0, _ = _At(x, F, np.zeros(3))
        zs = np.arange(0, vol0.shape[0], 1.0)
        e0 = mk_ext(vol0, 0)
        zsc = [_score(vol0, tm_levels[0], A0, np.array([z, *(cyx - origin[1:])]), c, W=W, pad=outside_penalty, ext=e0)
               for z in zs]
        t0 = np.array([zs[int(np.argmax(zsc))], *(cyx - origin[1:])])
        obj0 = (_calibrate(vol0, tm_levels[0], A0, t0, c, ngf_weight, rng, W=W, pad=outside_penalty, ext=e0,
                           mind_weight=mind3d_weight) if ngf_weight > 0 else None)
        e0 = with_joint(e0, vol0, 0, A0, t0)
        best_s = None
        for k in range(max(1, n_starts)):
            xs = x if k == 0 else np.clip(x + _nudge(rng), lo_b, hi_b)
            xk, sk = _refine(vol0, tm_levels[0], c, xs, F, t0, bounds, obj0, W, outside_penalty, e0)
            if best_s is None or sk > best_s[1]:
                best_s = (xk, sk)
        x, sc = best_s
        cands.append(dict(score=sc, obj=obj0, obj0=obj0, x=x, t0=t0, origin=origin, crop=crop, coarse=pk, vol0=vol0,
                          ext=e0, ext0=e0))
        log(f"  candidate (y,x) {cyx.round(0)} coarse {pk['score']:.3f} -> 3D NCC {sc:.3f}")
    cands.sort(key=lambda d: -d["score"])

    for cd in cands[:n_finalists]:  # finish the best few at the finer levels
        cd["vol"], cd["fine"] = cd["vol0"], cd["score"]
        for li, (sm, tm) in enumerate(zip(smoothing[1:], tm_levels[1:]), start=1):
            cd["vol"] = standardize(bandpass(cd["crop"], sm, highpass_sigma))
            Ac, tc = _At(cd["x"], F, cd["t0"])
            el = mk_ext(cd["vol"], li)
            cd["obj"] = (_calibrate(cd["vol"], tm, Ac, tc, c, ngf_weight, rng, W=W, pad=outside_penalty, ext=el,
                                    mind_weight=mind3d_weight) if ngf_weight > 0 else None)
            cd["ext"] = with_joint(el, cd["vol"], li, Ac, tc)
            cd["x"], cd["fine"] = _refine(cd["vol"], tm, c, cd["x"], F, cd["t0"], bounds, cd["obj"], W, outside_penalty,
                                          cd["ext"])
    finalists = sorted(cands[:n_finalists], key=lambda d: -d["fine"])
    best = finalists[0]
    margin = best["fine"] - finalists[1]["fine"] if len(finalists) > 1 else float("nan")
    if evidence == "fused":
        margin = ev_margin

    A, t = _At(best["x"], F, best["t0"])
    M = homogeneous(A, t + best["origin"] - A @ c) @ np.diag([*scale, 1.0])
    levels = None
    if restart_continuation:
        levels = [(best["vol0"], tm_levels[0], best["obj0"], best["ext0"])]
        for li, (sm, tm) in enumerate(zip(smoothing[1:-1], tm_levels[1:-1]), start=1):  # intermediate levels, if any
            vl = standardize(bandpass(best["crop"], sm, highpass_sigma))
            levels.append((vl, tm, best["obj"], mk_ext(vl, li)))
        if len(smoothing) > 1:
            levels.append((best["vol"], tm_levels[-1], best["obj"], best["ext"]))
    dists = _stability(best["vol"], tm_levels[-1], c, best["x"], F, best["t0"], bounds, n_restarts, rng, best["obj"],
                       W=W, levels=levels, pad=outside_penalty, ext=best["ext"])
    tm_plain = standardize(bandpass(tmpl_raw, smoothing[-1], highpass_sigma))  # report plain NCC / NGF
    terms = score_terms(best["vol"], tm_plain, A, best["t0"] + best["x"][3:6], c)
    ncc_wedge = score_terms(best["vol"], tm_levels[-1], A, best["t0"] + best["x"][3:6], c, W)["ncc"] if W is not None else None
    log(f"  best: angles {best['x'][:3].round(2)}, scale {np.exp(best['x'][6] / 100):.4f}, "
        f"NCC {terms['ncc']:.3f}, NGF {terms['ngf']:.3f}, margin {margin:.3f}, "
        f"stability median {np.median(dists):.2f} vox")

    return AlignmentResult(
        matrix=M,
        ncc=terms["ncc"],
        in_plane_angle_deg=float(best["x"][0] % 360),
        tilt_y_deg=float(best["x"][1]),
        tilt_x_deg=float(best["x"][2]),
        relative_scale=float(np.exp(best["x"][6] / 100)),
        flip=tuple(int(v) for v in flip),
        coarse_score=best["coarse"]["score"],
        coarse_psr=cs["psr"],
        coarse_angle_contrast=float("nan"),
        stability_median_vox=float(np.median(dists)),
        stability_max_vox=float(np.max(dists)),
        converged_fraction=float(np.mean(dists < 1.0)),
        low_voxel_size_nm=low_voxel_size_nm,
        extra={
            "candidate_margin": float(margin),
            "margin_units": "z" if evidence == "fused" else "ncc",
            "evidence": evidence,
            "channels": list(channels) if evidence == "fused" else None,
            "ngf_weight": ngf_weight,
            "wedge_tilt": wedge_tilt,
            "ncc_wedge": ncc_wedge,
            "n_starts": n_starts,
            "restart_continuation": restart_continuation,
            "outside_penalty": outside_penalty,
            "inside_fraction": float(np.isfinite(_sample(best["vol"], A, best["t0"] + best["x"][3:6], c, tm_plain.shape)).mean()),
            "ngf_3d": terms["ngf"],
            "spectral_match": transfer,
            "mind3d_weight": mind3d_weight if not membrane3d_weight else 0.0,
            "membrane3d_weight": membrane3d_weight,
            "specimen": specimen,
            "patch": patch,
            "joint_reconstructions": 1 + len(extra_highs),
            "slab": slab_info if evidence == "fused" else None,
            "objective": best["fine"],
            "objective_calibration": list(best["obj"]) if best["obj"] is not None else None,
            "evidence_candidates": ([{"center_yx": e["center_yx"].tolist(), "z": e["score"]} for e in ev]
                                    if evidence == "fused" else None),
            "prior": {k: prior[k] for k in ("angle", "tilt_y", "tilt_x", "rel_scale")},
            "candidates": [{"center_yx": d["coarse"]["center_yx"].tolist(), "coarse": d["coarse"]["score"],
                            "ncc_3d": d["score"], "ncc_fine": d.get("fine")} for d in cands],
            "restart_distances_vox": dists,
        },
    )


def voxel_size_zyx(path: str | PathLike[str]) -> NDArray[np.float64]:
    """Voxel size in Angstrom, (z, y, x) order."""
    from hackathon_alignment.utils import get_voxel_size

    x, y, z = get_voxel_size(path)
    return np.array([z, y, x], float)


def align_mrc(low_path: str | PathLike[str], high_path: str | PathLike[str], **kwargs) -> AlignmentResult:
    """Align two MRC tomograms, taking the scale from their voxel sizes."""
    from hackathon_alignment.utils import get_mrc_stack

    v_low, v_high = voxel_size_zyx(low_path), voxel_size_zyx(high_path)
    kwargs.setdefault("low_voxel_size_nm", float(v_low[0]) / 10.0)
    return align_volumes(get_mrc_stack(low_path), get_mrc_stack(high_path), v_high / v_low, **kwargs)
