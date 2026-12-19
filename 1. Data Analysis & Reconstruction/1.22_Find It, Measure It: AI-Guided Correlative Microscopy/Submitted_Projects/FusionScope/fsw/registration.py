"""Cross-modal registration with quantified landmark error.

Strategy (used for every AFM -> SEM/BSD and EDS -> SEM pair):

1. *Coarse*: scale fixed from the physical pixel sizes, translation from a
   global masked normalised cross-correlation (Padfield 2012) of
   modality-invariant feature images (high-passed height vs high-passed BSD
   sum / BSD height, etc.).
2. *Fine*: many small tiles are matched independently (sub-pixel masked NCC)
   to produce control points.  These are the *independent landmarks* asked
   for in the challenge brief (scratches, pits, domains), not a single anchor.
3. *Model*: polynomial transforms of increasing order (translation,
   similarity, affine, quadratic) are fitted robustly to the control points;
   leave-one-out cross-validation reports the landmark error in µm for each
   model, and for the transform supplied with the data, so the choice of
   model is evidence-based.

The quadratic model is needed for brass: AFM slow-scan drift produces a
shear of ~0.5 µm across the field that no rigid transform can absorb.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve


# ----------------------------------------------------------------- utilities
def highpass(a: np.ndarray, sigma: float) -> np.ndarray:
    a = np.where(np.isfinite(a), a, np.nanmedian(a))
    return a - ndi.gaussian_filter(a, sigma)


def robust_norm(a, mask=None, lo=1, hi=99):
    v = a[mask] if mask is not None else a[np.isfinite(a)]
    p0, p1 = np.percentile(v, [lo, hi])
    return np.clip((a - p0) / (p1 - p0 + 1e-12), 0, 1)


def masked_ncc(fixed, fmask, moving, mmask, min_overlap_frac=0.2):
    """Masked normalised cross-correlation for all integer shifts.

    Returns (ncc, overlap) of shape fixed.shape + moving.shape - 1.  The
    shift that places moving[0,0] at fixed[oy, ox] is index (oy + Hm - 1,
    ox + Wm - 1).
    """
    f = np.where(fmask, fixed, 0.0)
    m = np.where(mmask, moving, 0.0)
    fm = fmask.astype(float)
    mm = mmask.astype(float)
    m_r, mm_r = m[::-1, ::-1], mm[::-1, ::-1]
    n = np.round(fftconvolve(fm, mm_r))
    nn = np.maximum(n, 1)
    sf = fftconvolve(f, mm_r)
    sm = fftconvolve(fm, m_r)
    sff = fftconvolve(f * f, mm_r)
    smm = fftconvolve(fm, m_r * m_r)
    sfm = fftconvolve(f, m_r)
    num = sfm - sf * sm / nn
    den = np.sqrt(np.maximum(sff - sf ** 2 / nn, 0) * np.maximum(smm - sm ** 2 / nn, 0))
    ok = (n > min_overlap_frac * mm.sum()) & (den > 1e-12)
    return np.where(ok, num / np.where(ok, den, 1), 0.0), n


def _subpixel_peak(c, i, j):
    """Parabolic sub-pixel refinement of a correlation peak."""
    def par(a, b, cc):
        d = a - 2 * b + cc
        return 0.0 if abs(d) < 1e-12 else 0.5 * (a - cc) / d
    dy = par(c[i - 1, j], c[i, j], c[i + 1, j]) if 0 < i < c.shape[0] - 1 else 0.0
    dx = par(c[i, j - 1], c[i, j], c[i, j + 1]) if 0 < j < c.shape[1] - 1 else 0.0
    return float(np.clip(dy, -1, 1)), float(np.clip(dx, -1, 1))


# ------------------------------------------------------------ polynomial map
def _design(x, y, order):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    cols = [np.ones_like(x)]
    if order >= 1:
        cols += [x, y]
    if order >= 2:
        cols += [x * x, x * y, y * y]
    if order >= 3:
        cols += [x ** 3, x * x * y, x * y * y, y ** 3]
    return np.stack(cols, -1)


@dataclass
class PolyMap:
    """Maps fixed-grid pixel coordinates (col, row) -> moving pixel coords.

    kind: 'translation' (scale fixed), 'similarity', 'affine', 'quadratic'.
    Coordinates are normalised by `norm` for conditioning.
    """

    kind: str
    cx: np.ndarray
    cy: np.ndarray
    norm: float = 1000.0
    base_scale: tuple = (1.0, 1.0)  # moving px per fixed px (for translation model)

    def __call__(self, c, r):
        c = np.asarray(c, float) / self.norm
        r = np.asarray(r, float) / self.norm
        if self.kind == "translation":
            return (self.cx[0] + self.base_scale[0] * c * self.norm,
                    self.cy[0] + self.base_scale[1] * r * self.norm)
        if self.kind == "similarity":
            a, b, tx, ty = self.cx
            return (a * c * self.norm - b * r * self.norm + tx, b * c * self.norm + a * r * self.norm + ty)
        order = {"affine": 1, "quadratic": 2, "cubic": 3}[self.kind]
        D = _design(c, r, order)
        return D @ self.cx, D @ self.cy

    @classmethod
    def fit(cls, fc, fr, mc, mr, kind, base_scale=(1.0, 1.0), weights=None, norm=1000.0):
        fc, fr, mc, mr = (np.asarray(v, float) for v in (fc, fr, mc, mr))
        w = np.ones_like(fc) if weights is None else np.asarray(weights, float)
        sw = np.sqrt(w)
        if kind == "translation":
            tx = np.average(mc - base_scale[0] * fc, weights=w)
            ty = np.average(mr - base_scale[1] * fr, weights=w)
            return cls(kind, np.array([tx]), np.array([ty]), norm, base_scale)
        if kind == "similarity":
            # mc = a*fc - b*fr + tx ; mr = b*fc + a*fr + ty   (aspect ratio assumed ~1)
            A = np.zeros((2 * len(fc), 4))
            A[0::2] = np.c_[fc, -fr, np.ones_like(fc), np.zeros_like(fc)]
            A[1::2] = np.c_[fr, fc, np.zeros_like(fc), np.ones_like(fc)]
            rhs = np.empty(2 * len(fc))
            rhs[0::2], rhs[1::2] = mc, mr
            W = np.repeat(sw, 2)
            p, *_ = np.linalg.lstsq(A * W[:, None], rhs * W, rcond=None)
            return cls(kind, p, p, norm, base_scale)
        order = {"affine": 1, "quadratic": 2, "cubic": 3}[kind]
        D = _design(fc / norm, fr / norm, order)
        px, *_ = np.linalg.lstsq(D * sw[:, None], mc * sw, rcond=None)
        py, *_ = np.linalg.lstsq(D * sw[:, None], mr * sw, rcond=None)
        return cls(kind, px, py, norm, base_scale)


def warp_to_fixed(moving: np.ndarray, pmap, fixed_shape, order=1, cval=np.nan):
    """Resample `moving` onto the fixed grid using fixed->moving map."""
    rr, cc = np.mgrid[0:fixed_shape[0], 0:fixed_shape[1]]
    mc, mr = pmap(cc.ravel(), rr.ravel())
    mc = mc.reshape(fixed_shape)
    mr = mr.reshape(fixed_shape)
    src = np.where(np.isfinite(moving), moving, 0.0)
    out = ndi.map_coordinates(src, [mr, mc], order=order, mode="constant", cval=0.0)
    inside = (mc >= 0) & (mc <= moving.shape[1] - 1) & (mr >= 0) & (mr <= moving.shape[0] - 1)
    fin = ndi.map_coordinates(np.isfinite(moving).astype(float), [mr, mc], order=0, mode="constant", cval=0) > 0.5
    return np.where(inside & fin, out, cval)


# ------------------------------------------------------------- registration
@dataclass
class RegistrationResult:
    model: PolyMap
    control_points: np.ndarray  # columns: fixed_c, fixed_r, moving_c, moving_r, ncc
    loo: dict = field(default_factory=dict)  # kind -> buffered (pixel-independent) hold-out error
    loo_internal: dict = field(default_factory=dict)  # kind -> plain LOO over overlapping tiles (internal residual)
    tile: int = 0
    fixed_px_um: float = 1.0
    notes: list = field(default_factory=list)

    def summary(self):
        return {
            "model": self.model.kind,
            "n_control_points": int(len(self.control_points)),
            "independent_tile_holdout_um": self.loo,
            "internal_loo_residual_um": self.loo_internal,
            "notes": self.notes,
        }


def global_offset(fixed, fmask, moving_on_fixed_scale, min_overlap=0.3):
    """Integer offset (ox, oy) of moving[0,0] on the fixed grid via masked NCC."""
    mmask = np.isfinite(moving_on_fixed_scale)
    m = np.where(mmask, moving_on_fixed_scale, 0)
    c, n = masked_ncc(fixed, fmask, m, mmask, min_overlap)
    i = np.unravel_index(np.argmax(c), c.shape)
    H, W = moving_on_fixed_scale.shape
    second = np.sort(c.ravel())[-200]  # crude peak-to-background ratio
    return i[1] - W + 1, i[0] - H + 1, float(c[i]), float(c[i] / max(second, 1e-6))


def tile_control_points(fixed, fmask, moving_on_fixed, tile=160, step=80, search=24, min_ncc=0.2,
                        exclude=None):
    """Local shifts between fixed and already-warped moving feature images.

    Returns array rows (c_centre, r_centre, dc, dr, ncc) meaning that the
    content at fixed (c, r) is found at warped-moving (c + dc, r + dr).
    """
    H, W = fixed.shape
    out = []
    for r0 in range(0, H - tile + 1, step):
        for c0 in range(0, W - tile + 1, step):
            sl = (slice(r0, r0 + tile), slice(c0, c0 + tile))
            fm = fmask[sl]
            mv = moving_on_fixed[sl]
            mm = np.isfinite(mv)
            if fm.mean() < 0.9 or mm.mean() < 0.9:
                continue
            if exclude is not None and exclude[sl].mean() > 0.05:
                continue
            fi = fixed[sl]
            if np.nanstd(fi[fm]) < 1e-12 or np.nanstd(mv[mm]) < 1e-12:
                continue
            # moving patch is the central part, searched within the fixed tile
            inner = slice(search, tile - search)
            mpatch = mv[inner, inner]
            mmask = mm[inner, inner]
            c, n = masked_ncc(fi, fm, np.where(mmask, mpatch, 0), mmask, 0.95)
            Hm = mpatch.shape[0]
            # index for zero shift: moving[0,0] at fixed[search, search]
            z = search + Hm - 1
            cc = c[z - search:z + search + 1, z - search:z + search + 1]
            i, j = np.unravel_index(np.argmax(cc), cc.shape)
            if cc[i, j] < min_ncc or i in (0, cc.shape[0] - 1) or j in (0, cc.shape[1] - 1):
                continue
            sy, sx = _subpixel_peak(cc, i, j)
            # moving content shifted by (j - search) in fixed => fixed(c) == moving(c - shift)
            dr = -(i - search + sy)
            dc = -(j - search + sx)
            out.append((c0 + tile / 2, r0 + tile / 2, dc, dr, cc[i, j]))
    return np.array(out).reshape(-1, 5)


def _robust_fit(fc, fr, mc, mr, kind, base_scale, w, n_iter=3):
    keep = np.ones(len(fc), bool)
    model = None
    for _ in range(n_iter):
        model = PolyMap.fit(fc[keep], fr[keep], mc[keep], mr[keep], kind, base_scale, w[keep])
        pc, pr = model(fc, fr)
        res = np.hypot(pc - mc, pr - mr)
        mad = np.median(res[keep]) * 1.4826 + 1e-6
        new = res < max(3.0 * mad, 1.0)
        if new.sum() < {"translation": 2, "similarity": 3, "affine": 4, "quadratic": 7, "cubic": 11}[kind] + 2:
            break
        if np.array_equal(new, keep):
            break
        keep = new
    return model, keep


def loo_error(cp, kind, base_scale, moving_px_um, buffer_px=None):
    """Hold-one-out landmark error (µm, moving-image units).

    buffer_px: if given, control points within this Chebyshev distance of the
    held-out one (i.e. whose tiles overlap it) are also excluded from the fit.
    """
    fc, fr, mc, mr, w = cp.T
    errs = []
    need = {"translation": 2, "similarity": 3, "affine": 4, "quadratic": 7, "cubic": 11}[kind] + 2
    for i in range(len(fc)):
        m = np.ones(len(fc), bool)
        m[i] = False
        if buffer_px:
            m &= np.maximum(np.abs(fc - fc[i]), np.abs(fr - fr[i])) >= buffer_px
        if m.sum() < need:
            continue
        model, keep = _robust_fit(fc[m], fr[m], mc[m], mr[m], kind, base_scale, w[m])
        pc, pr = model(fc[i:i + 1], fr[i:i + 1])
        errs.append(np.hypot((pc[0] - mc[i]) * moving_px_um[0], (pr[0] - mr[i]) * moving_px_um[1]))
    errs = np.array(errs)
    if len(errs) == 0:
        return {"median_um": float("nan"), "p90_um": float("nan"), "rms_um": float("nan"), "n": 0}
    return {"median_um": float(np.median(errs)), "p90_um": float(np.percentile(errs, 90)),
            "rms_um": float(np.sqrt(np.mean(errs ** 2))), "n": int(len(errs))}


def _extrema(img, mask, sigma, n_max, min_sep):
    from skimage.feature import peak_local_max
    a = ndi.gaussian_filter(np.where(mask, img, np.nanmedian(img[mask])), sigma)
    a = (a - np.median(a[mask])) / (1.4826 * np.median(np.abs(a[mask] - np.median(a[mask]))) + 1e-12)
    pts = []
    for sgn in (1, -1):
        pk = peak_local_max(sgn * np.where(mask, a, 0), min_distance=min_sep, threshold_abs=3.0, num_peaks=n_max,
                            exclude_border=int(3 * sigma))
        pts += [(c, r, sgn) for r, c in pk]
    return np.array(pts, float).reshape(-1, 3)


def feature_landmark_check(fixed_feat, fixed_mask, moving_feat, model, moving_px_um, sigma_fixed=3.0,
                           max_dist_um=1.0, n_max=150):
    """Independent landmarks: extrema detected separately in each modality.

    Features are local maxima/minima of the smoothed feature images (pits,
    particles, domain centres), localised to the pixel and matched one-to-one
    (mutual nearest neighbours, same polarity) after mapping the fixed points
    through `model`.  None of these points is used by the registration fit.
    """
    sx, sy = model.base_scale
    mmask = np.isfinite(moving_feat)
    mv = np.where(mmask, moving_feat, np.nanmedian(moving_feat))
    fp = _extrema(fixed_feat, fixed_mask, sigma_fixed, n_max, int(4 * sigma_fixed))
    mp = _extrema(mv, ndi.binary_erosion(mmask, iterations=5), sigma_fixed * sx, n_max, max(int(4 * sigma_fixed * sx), 2))
    if len(fp) == 0 or len(mp) == 0:
        return {"n": 0, "median_um": float("nan"), "p90_um": float("nan")}
    pc, pr = model(fp[:, 0], fp[:, 1])
    D = np.hypot((pc[:, None] - mp[None, :, 0]) * moving_px_um[0], (pr[:, None] - mp[None, :, 1]) * moving_px_um[1])
    D[fp[:, None, 2] != mp[None, :, 2]] = np.inf
    i_best = D.argmin(1)
    j_best = D.argmin(0)
    pairs = [(i, i_best[i]) for i in range(len(fp)) if j_best[i_best[i]] == i and D[i, i_best[i]] <= max_dist_um]
    e = np.array([D[i, j] for i, j in pairs])
    if len(e) == 0:
        return {"n": 0, "n_fixed": int(len(fp)), "n_moving": int(len(mp)), "median_um": float("nan"), "p90_um": float("nan")}
    return {"n": int(len(e)), "n_fixed": int(len(fp)), "n_moving": int(len(mp)), "median_um": float(np.median(e)),
            "p90_um": float(np.percentile(e, 90)), "max_match_dist_um": max_dist_um,
            "fixed_xy": fp[[i for i, _ in pairs], :2].tolist(), "err_um": e.tolist()}


def eval_transform_on_cp(cp, fn, moving_px_um):
    """Landmark error of an arbitrary fixed->moving transform `fn`."""
    if len(cp) == 0:
        return {"median_um": float("nan"), "p90_um": float("nan"), "rms_um": float("nan"), "n": 0}
    fc, fr, mc, mr, _ = cp.T
    pc, pr = fn(fc, fr)
    e = np.hypot((pc - mc) * moving_px_um[0], (pr - mr) * moving_px_um[1])
    return {"median_um": float(np.median(e)), "p90_um": float(np.percentile(e, 90)),
            "rms_um": float(np.sqrt(np.mean(e ** 2))), "n": int(len(e))}


def register(fixed_feat, fixed_mask, moving_feat, scale, init_offset=None, kinds=("translation", "similarity", "affine", "quadratic"),
             final_kind="quadratic", tile=160, step=80, search=24, min_ncc=0.2, n_iter=3, moving_px_um=(1.0, 1.0),
             exclude=None, global_min_overlap=0.3, verbose=False):
    """Register a moving feature image to a fixed one.

    scale: (sx, sy) = moving px per fixed px (from physical pixel sizes).
    Returns RegistrationResult with final model and LOO errors per model kind.
    """
    notes = []
    sx, sy = scale
    if init_offset is None:
        mz = ndi.zoom(np.where(np.isfinite(moving_feat), moving_feat, np.nanmedian(moving_feat)), (1 / sy, 1 / sx), order=1)
        ox, oy, peak, ratio = global_offset(fixed_feat, fixed_mask, mz, global_min_overlap)
        notes.append(f"global NCC peak {peak:.3f} (peak/background {ratio:.2f}) at offset ({ox},{oy}) fixed px")
    else:
        ox, oy = init_offset
    # fixed -> moving: m = (f - o) * s
    model = PolyMap("translation", np.array([-ox * sx]), np.array([-oy * sy]), base_scale=(sx, sy))
    cp = None
    for it in range(n_iter):
        warped = warp_to_fixed(moving_feat, model, fixed_feat.shape)
        tiles = tile_control_points(fixed_feat, fixed_mask, warped, tile, step, search if it == 0 else max(6, search // 3),
                                    min_ncc, exclude)
        if len(tiles) < 8:
            notes.append(f"iteration {it}: only {len(tiles)} tiles matched; keeping previous model")
            break
        fc, fr = tiles[:, 0], tiles[:, 1]
        mc, mr = model(fc + tiles[:, 2], fr + tiles[:, 3])
        cp = np.c_[fc, fr, mc, mr, tiles[:, 4]]
        kind = final_kind if it == n_iter - 1 else ("affine" if it == 0 else final_kind)
        model, keep = _robust_fit(cp[:, 0], cp[:, 1], cp[:, 2], cp[:, 3], kind, (sx, sy), cp[:, 4])
        if verbose:
            print(f"iter {it}: {len(tiles)} tiles, kept {keep.sum()}, median |shift| {np.median(np.hypot(tiles[:,2], tiles[:,3])):.2f}px")
        cp = cp[keep]
    res = RegistrationResult(model, cp if cp is not None else np.zeros((0, 5)), {}, notes=notes, tile=tile)
    if cp is not None and len(cp) >= 12:
        for k in kinds:
            res.loo[k] = loo_error(cp, k, (sx, sy), moving_px_um, buffer_px=tile)
            res.loo_internal[k] = loo_error(cp, k, (sx, sy), moving_px_um)
    return res
