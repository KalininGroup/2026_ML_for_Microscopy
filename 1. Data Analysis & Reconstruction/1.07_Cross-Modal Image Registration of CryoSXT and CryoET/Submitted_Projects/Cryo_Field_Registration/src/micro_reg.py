"""micro_reg: cross-modal rigid/similarity registration for cryoSXT and cryoET.

Core idea: intensity is not comparable between a soft X-ray absorption image and a
TEM image, so nothing is matched on intensity. Both images are converted to a
modality-independent neighbourhood descriptor (MIND, Heinrich et al., Med. Image
Anal. 16 (2012) 1423) and matched with masked normalised cross-correlation
(Padfield, IEEE TIP 21 (2012) 2706) evaluated over every translation by FFT, inside
an exhaustive grid over mirror x rotation x scale.

All public functions take and return plain numpy arrays. No file in this module
reads anything outside the paths it is given.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.fft import next_fast_len

# --------------------------------------------------------------------------- io


def read_mrc(path):
    """Minimal MRC2014 reader (modes 0,1,2,6). Returns (volume[z,y,x], voxel_A)."""
    import struct

    modes = {0: "<i1", 1: "<i2", 2: "<f4", 6: "<u2", 12: "<f2"}
    with open(path, "rb") as f:
        h = f.read(1024)
        nx, ny, nz, mode = struct.unpack("<4i", h[0:16])
        mx, my, mz = struct.unpack("<3i", h[28:40])
        xlen, ylen, zlen = struct.unpack("<3f", h[40:52])
        nsym = struct.unpack("<i", h[92:96])[0]
        if nsym:
            f.read(nsym)
        dt = np.dtype(modes[mode])
        buf = f.read(nx * ny * nz * dt.itemsize)
    vol = np.frombuffer(buf, dtype=dt).reshape(nz, ny, nx).astype(np.float32)
    vox = (
        xlen / mx if mx else 0.0,
        ylen / my if my else 0.0,
        zlen / mz if mz else 0.0,
    )
    return vol, vox


def read_tiff_gray(path):
    """Read a TIFF as float32 greyscale (RGB collapses to channel 0)."""
    import tifffile

    a = tifffile.imread(path)
    if a.ndim == 3 and a.shape[-1] in (3, 4):
        a = a[..., 0]
    return a.astype(np.float32)


# ------------------------------------------------------------- preprocessing


def content_mask(img, border_frac=0.0):
    """Mask of real detector content: drops exact-zero padding and saturated runs.

    Both modalities arrive padded with zeros where the mosaic/montage has no tile.
    Without this mask every similarity measure locks onto the black border.
    """
    m = np.isfinite(img)
    m &= img > img.min() + 1e-6
    hi = np.percentile(img[m], 99.98) if m.any() else np.inf
    m &= img < hi
    # erode so that the mask does not include the ragged montage edge
    m = ndi.binary_erosion(m, structure=np.ones((9, 9)), border_value=0)
    m = ndi.binary_opening(m, structure=np.ones((5, 5)))
    if border_frac > 0:
        h, w = img.shape
        b = int(round(border_frac * min(h, w)))
        if b:
            m[:b] = m[-b:] = False
            m[:, :b] = m[:, -b:] = False
    return m


def bandpass(img, mask, lo=2.0, hi=40.0):
    """Difference-of-Gaussians band-pass with the mask's mean filling the holes.

    Removes the slow illumination/thickness ramp (different in each modality) and
    the pixel noise, keeping the structure scale that both modalities resolve.
    """
    fill = img[mask].mean() if mask.any() else 0.0
    x = np.where(mask, img, fill).astype(np.float32)
    return ndi.gaussian_filter(x, lo) - ndi.gaussian_filter(x, hi)


MIND_OFFSETS = ((0, 1), (1, 0), (0, -1), (-1, 0), (1, 1), (-1, 1))


def mind(img, mask, sigma=1.0, radius=2):
    """MIND descriptor, one channel per offset. Returns (C,H,W) float32 in [0,1].

    D(x,r) = patch-mean of (I(x) - I(x+r))^2 ; V(x) = mean_r D(x,r) ;
    MIND(x,r) = exp(-D(x,r)/V(x)), then divided by its per-pixel maximum.
    Invariant to any smooth monotone or inverted intensity mapping, which is what
    makes it usable across modalities.
    """
    fill = img[mask].mean() if mask.any() else 0.0
    im = np.where(mask, img, fill).astype(np.float32)
    im = ndi.gaussian_filter(im, sigma)
    k = np.ones((2 * radius + 1, 2 * radius + 1), np.float32)
    k /= k.sum()
    chans = []
    for dy, dx in MIND_OFFSETS:
        d = (im - np.roll(np.roll(im, dy, 0), dx, 1)) ** 2
        chans.append(ndi.convolve(d, k, mode="nearest"))
    D = np.stack(chans).astype(np.float32)
    V = D.mean(0) + 1e-8
    V = np.maximum(V, 1e-3 * np.median(V))
    M = np.exp(-D / V)
    M /= M.max(0, keepdims=True) + 1e-8
    return M.astype(np.float32)


def gradmag(img, mask, sigma=2.0):
    """Gradient magnitude, locally contrast-normalised. Ablation descriptor."""
    fill = img[mask].mean() if mask.any() else 0.0
    im = ndi.gaussian_filter(np.where(mask, img, fill).astype(np.float32), sigma)
    gy, gx = np.gradient(im)
    g = np.hypot(gy, gx)
    loc = ndi.gaussian_filter(g, 8 * sigma) + 1e-8
    return (g / loc)[None].astype(np.float32)


def intensity(img, mask, sigma=2.0):
    """Plain band-passed intensity. Ablation descriptor: the thing that should fail."""
    fill = img[mask].mean() if mask.any() else 0.0
    im = ndi.gaussian_filter(np.where(mask, img, fill).astype(np.float32), sigma)
    return im[None].astype(np.float32)


DESCRIPTORS = {"mind": mind, "gradmag": gradmag, "intensity": intensity}


# --------------------------------------------------- masked NCC over translation


def _masked_ncc_surface(F, M, Fm, Mm, min_overlap_frac=0.25):
    """Masked normalised cross-correlation of multi-channel F (fixed) and M (moving).

    Shapes (C,Hf,Wf) and (C,Hm,Wm); masks Fm, Mm are boolean of the same 2-D shape.
    Returns (surface, n_overlap) on the full linear-correlation grid, where the
    surface index (i,j) corresponds to placing the moving origin at an offset
    recovered by `_peak_to_shift`.  Padfield's formulation, done per channel and
    averaged, so that only pixels valid in BOTH images contribute.
    """
    Hf, Wf = Fm.shape
    Hm, Wm = Mm.shape
    sh = (Hf + Hm - 1, Wf + Wm - 1)
    fs = [int(next_fast_len(s)) for s in sh]

    def ft(a):
        return np.fft.rfft2(a, s=fs)

    fm = Fm.astype(np.float32)
    mm = Mm.astype(np.float32)
    mm_r = mm[::-1, ::-1]
    FTfm, FTmm = ft(fm), ft(mm_r)
    n = np.fft.irfft2(FTfm * FTmm, s=fs)[: sh[0], : sh[1]]
    n = np.maximum(np.round(n), 0.0)
    # The overlap floor is taken on the MOVING mask, not on min(fixed, moving):
    # the question is always "where does this small field sit inside the large
    # one", so a placement that hangs most of the moving image off the edge is
    # not a candidate. With the floor on min(...) the measure preferred 25 %-
    # overlap placements, which scored higher than the true full-overlap one.
    valid = n >= min_overlap_frac * mm.sum()

    acc = np.zeros(sh, np.float32)
    used = 0
    for c in range(F.shape[0]):
        f = np.where(Fm, F[c], 0.0).astype(np.float32)
        m = np.where(Mm, M[c], 0.0).astype(np.float32)
        m_r = m[::-1, ::-1]
        FTf, FTm = ft(f), ft(m_r)
        FTf2, FTm2 = ft(f * f), ft(m_r * m_r)
        num = np.fft.irfft2(FTf * FTm, s=fs)[: sh[0], : sh[1]]
        sf = np.fft.irfft2(FTf * FTmm, s=fs)[: sh[0], : sh[1]]
        sm = np.fft.irfft2(FTfm * FTm, s=fs)[: sh[0], : sh[1]]
        sf2 = np.fft.irfft2(FTf2 * FTmm, s=fs)[: sh[0], : sh[1]]
        sm2 = np.fft.irfft2(FTfm * FTm2, s=fs)[: sh[0], : sh[1]]
        nn = np.maximum(n, 1.0)
        cov = num - sf * sm / nn
        vf = np.maximum(sf2 - sf * sf / nn, 0.0)
        vm = np.maximum(sm2 - sm * sm / nn, 0.0)
        den = np.sqrt(vf * vm) + 1e-8
        acc += np.where(valid, cov / den, 0.0)
        used += 1
    acc /= used
    acc = np.clip(acc, -1.0, 1.0)
    acc[~valid] = -1.0
    return acc, n


def _peak_to_shift(idx, moving_shape):
    """Convert a correlation-surface index to the shift of the moving image."""
    Hm, Wm = moving_shape
    return (idx[0] - (Hm - 1), idx[1] - (Wm - 1))


def _psr(surface, peak_idx, radius=5):
    """Peak-to-sidelobe ratio: how far the peak stands above the rest of the surface."""
    s = surface.copy()
    valid = s > -0.999
    y, x = peak_idx
    y0, y1 = max(0, y - radius), min(s.shape[0], y + radius + 1)
    x0, x1 = max(0, x - radius), min(s.shape[1], x + radius + 1)
    side = valid.copy()
    side[y0:y1, x0:x1] = False
    if side.sum() < 50:
        return 0.0
    v = s[side]
    sd = v.std()
    if sd < 1e-9:
        return 0.0
    return float((s[y, x] - v.mean()) / sd)


# --------------------------------------------------------------- the engine


def _resample(img, mask, mirror, theta_deg, scale, order=1):
    """Apply mirror, then rotation, then isotropic scale to image and mask."""
    im, mk = img, mask.astype(np.float32)
    if mirror:
        im, mk = im[:, ::-1], mk[:, ::-1]
    if abs(theta_deg) > 1e-9:
        fill = im[mk > 0.5].mean() if (mk > 0.5).any() else 0.0
        im = ndi.rotate(im, theta_deg, reshape=True, order=order, cval=fill, prefilter=False)
        mk = ndi.rotate(mk, theta_deg, reshape=True, order=1, cval=0.0, prefilter=False)
    if abs(scale - 1.0) > 1e-9:
        im = ndi.zoom(im, scale, order=order, prefilter=False)
        mk = ndi.zoom(mk, scale, order=1, prefilter=False)
    return im.astype(np.float32), mk > 0.6


def register_similarity(
    fixed,
    moving,
    fixed_mask=None,
    moving_mask=None,
    descriptor="mind",
    thetas=None,
    scales=None,
    mirrors=(False, True),
    min_overlap_frac=0.25,
    refine=True,
):
    """Find the similarity transform that maps `moving` onto `fixed`.

    Returns a dict with keys: mirror, theta_deg, scale, shift (dy,dx in fixed px),
    score, psr, margin, affine (3x3, fixed <- moving, row/col order), n_grid.
    Both images must already be on the same nominal pixel size if one is known;
    `scales` searches whatever residual scale remains.
    """
    if thetas is None:
        thetas = np.arange(-180, 180, 3.0)
    if scales is None:
        scales = np.exp(np.linspace(np.log(0.6), np.log(1.6), 17))
    if fixed_mask is None:
        fixed_mask = np.ones(fixed.shape, bool)
    if moving_mask is None:
        moving_mask = np.ones(moving.shape, bool)

    dfun = DESCRIPTORS[descriptor]
    F = dfun(fixed, fixed_mask)
    Fm = fixed_mask

    records = []
    best = None
    for mir in mirrors:
        for th in thetas:
            for sc in scales:
                mi, mk = _resample(moving, moving_mask, mir, float(th), float(sc))
                if mk.sum() < 200 or mi.shape[0] < 8 or mi.shape[1] < 8:
                    continue
                M = dfun(mi, mk)
                surf, _ = _masked_ncc_surface(F, M, Fm, mk, min_overlap_frac)
                idx = np.unravel_index(int(np.argmax(surf)), surf.shape)
                sco = float(surf[idx])
                rec = dict(
                    mirror=bool(mir), theta_deg=float(th), scale=float(sc),
                    shift=_peak_to_shift(idx, mi.shape), score=sco,
                    psr=_psr(surf, idx),
                )
                records.append(rec)
                if best is None or sco > best["score"]:
                    best = dict(rec)

    if best is None:
        raise RuntimeError("no valid grid point")

    # margin: best score among grid points far from the winner in (theta, scale, mirror)
    far = [
        r["score"]
        for r in records
        if r["mirror"] != best["mirror"]
        or _angdiff(r["theta_deg"], best["theta_deg"]) > 10.0
        or abs(np.log(r["scale"] / best["scale"])) > np.log(1.10)
    ]
    second = max(far) if far else 0.0
    best["margin"] = float(best["score"] / second) if second > 1e-6 else float("inf")
    best["second_score"] = float(second)
    best["n_grid"] = len(records)

    if refine:
        best = _refine(fixed, moving, Fm, moving_mask, F, dfun, best, min_overlap_frac)

    best["affine"] = similarity_affine(
        best["mirror"], best["theta_deg"], best["scale"], best["shift"], moving.shape
    )
    return best


def _angdiff(a, b):
    d = abs((a - b + 180.0) % 360.0 - 180.0)
    return d


def _refine(fixed, moving, Fm, Mm, F, dfun, best, min_overlap_frac):
    """Local refinement of theta and scale around the grid winner."""
    th0, sc0 = best["theta_deg"], best["scale"]
    out = dict(best)
    for dth, dsc in [(1.0, 1.04), (0.3, 1.012)]:
        ths = th0 + np.array([-2, -1, 0, 1, 2]) * dth
        scs = sc0 * dsc ** np.array([-2, -1, 0, 1, 2])
        for th in ths:
            for sc in scs:
                mi, mk = _resample(moving, Mm, out["mirror"], float(th), float(sc))
                if mk.sum() < 200:
                    continue
                M = dfun(mi, mk)
                surf, _ = _masked_ncc_surface(F, M, Fm, mk, min_overlap_frac)
                idx = np.unravel_index(int(np.argmax(surf)), surf.shape)
                s = float(surf[idx])
                if s > out["score"]:
                    out.update(
                        score=s, theta_deg=float(th), scale=float(sc),
                        shift=_peak_to_shift(idx, mi.shape), psr=_psr(surf, idx),
                    )
        th0, sc0 = out["theta_deg"], out["scale"]
    return out


def similarity_affine(mirror, theta_deg, scale, shift, moving_shape):
    """3x3 matrix mapping moving (row,col,1) -> fixed (row,col,1).

    Convention: moving is first mirrored about its vertical centre line, then rotated
    anticlockwise by theta about its own centre, then scaled about its centre, then
    translated so that its (rotated, scaled) bounding box origin lands at `shift`.
    This is exactly the composition `_resample` applies, written in closed form, so
    the matrix and the engine's resampling cannot disagree.
    """
    Hm, Wm = moving_shape
    t = np.deg2rad(theta_deg)
    c, s = np.cos(t), np.sin(t)
    S = np.eye(3)
    if mirror:
        S = np.array([[1, 0, 0], [0, -1, Wm - 1.0], [0, 0, 1]])
    # centre the moving image
    T1 = np.array([[1, 0, -(Hm - 1) / 2.0], [0, 1, -(Wm - 1) / 2.0], [0, 0, 1]])
    # Sign fixed against a delta-function test of _resample (src/test_affine.py):
    # ndi.rotate(angle=+theta) maps the centred moving point (r,c) to
    # (c*cos - s*sin, s*cos + c*sin) in the enlarged output frame.
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    Z = np.diag([scale, scale, 1.0])
    # new bounding box of the rotated+scaled image
    Hr = scale * (abs(Hm * c) + abs(Wm * s))
    Wr = scale * (abs(Hm * s) + abs(Wm * c))
    T2 = np.array([[1, 0, (Hr - 1) / 2.0], [0, 1, (Wr - 1) / 2.0], [0, 0, 1]])
    T3 = np.array([[1, 0, float(shift[0])], [0, 1, float(shift[1])], [0, 0, 1]])
    return T3 @ T2 @ Z @ R @ T1 @ S


def quadrant_consistency(fixed, moving, Fm, Mm, best, descriptor="mind",
                         min_overlap_frac=0.10):
    """Split the moving image into 4 quadrants, register each at the winning
    rotation/scale, and report the RMS scatter (fixed px) of the implied full-image
    translation. An independent handle on reliability: a real match agrees across
    the field, a spurious one does not."""
    dfun = DESCRIPTORS[descriptor]
    F = dfun(fixed, Fm)
    Hm, Wm = moving.shape
    hy, hx = Hm // 2, Wm // 2
    quads = [(slice(0, hy), slice(0, hx)), (slice(0, hy), slice(hx, Wm)),
             (slice(hy, Hm), slice(0, hx)), (slice(hy, Hm), slice(hx, Wm))]
    implied = []
    for sy, sx in quads:
        sub, subm = moving[sy, sx], Mm[sy, sx]
        if subm.sum() < 200:
            continue
        mi, mk = _resample(sub, subm, best["mirror"], best["theta_deg"], best["scale"])
        if mk.sum() < 200:
            continue
        M = dfun(mi, mk)
        surf, _ = _masked_ncc_surface(F, M, Fm, mk, min_overlap_frac)
        idx = np.unravel_index(int(np.argmax(surf)), surf.shape)
        sh = _peak_to_shift(idx, mi.shape)
        # where does the quadrant's own origin sit in the full moving image?
        A = best["affine"]
        corner = np.array([sy.start, sx.start, 1.0])
        pred_full = (A @ corner)[:2]
        # the quadrant placed on its own says its own bounding-box corner is at sh,
        # but the quadrant was rotated about its own centre, so recompose:
        Aq = similarity_affine(best["mirror"], best["theta_deg"], best["scale"], sh,
                               sub.shape)
        pred_q = (Aq @ np.array([0.0, 0.0, 1.0]))[:2]
        implied.append(pred_q - pred_full)
    if len(implied) < 2:
        return float("nan"), 0
    im = np.array(implied)
    im = im - im.mean(0)
    return float(np.sqrt((im ** 2).sum(1).mean())), len(implied)


# thresholds frozen in results/CONTROL_BATTERY.md before real data was opened
PSR_MIN, MARGIN_MIN, QUAD_RMS_MAX = 6.0, 1.05, 12.0


def verdict(psr, margin, quad_rms):
    # a non-finite quad_rms means the consistency check could not be evaluated,
    # which counts as a failure, not as a pass.
    ok = (psr >= PSR_MIN) and (margin >= MARGIN_MIN) and (
        np.isfinite(quad_rms) and quad_rms <= QUAD_RMS_MAX
    )
    return "PASS" if ok else "FAIL"


# ------------------------------------------------------- coarse-to-fine search


def _downscale(img, mask, factor):
    if factor <= 1.0 + 1e-9:
        return img, mask
    im = ndi.zoom(img, 1.0 / factor, order=1, prefilter=False)
    mk = ndi.zoom(mask.astype(np.float32), 1.0 / factor, order=1, prefilter=False) > 0.8
    return im.astype(np.float32), mk


def _eval_point(F, dfun, fixed_mask, moving, moving_mask, mir, th, sc,
                min_overlap_frac):
    mi, mk = _resample(moving, moving_mask, mir, float(th), float(sc))
    if mk.sum() < 100 or min(mi.shape) < 8:
        return None
    M = dfun(mi, mk)
    surf, nov = _masked_ncc_surface(F, M, fixed_mask, mk, min_overlap_frac)
    idx = np.unravel_index(int(np.argmax(surf)), surf.shape)
    n_ov = float(nov[idx])
    # Grid points are ranked on the peak-to-sidelobe ratio, not on the raw NCC.
    # Raw NCC is not comparable between grid points: a smaller scale leaves fewer
    # overlapping pixels, and a correlation of few samples is larger by chance,
    # so ranking on raw NCC drove the search to the smallest scale in the range.
    # Rescaling by sqrt(n) overcorrects and drives it to the largest. The PSR
    # standardises each peak against the spread of its own correlation surface,
    # which absorbs both the sample count and the number of translations tested.
    # The raw NCC is still reported as `score`.
    return dict(mirror=bool(mir), theta_deg=float(th), scale=float(sc),
                shift=_peak_to_shift(idx, mi.shape), score=float(surf[idx]),
                n_overlap=n_ov, sel=_psr(surf, idx), psr=_psr(surf, idx))


def register_pyramid(
    fixed, moving, fixed_mask, moving_mask,
    coarse_size=112, coarse_dtheta=6.0, scale_lo=0.6, scale_hi=1.6, n_scales=9,
    theta_lo=-180.0, theta_hi=180.0,
    mirrors=(False, True), top_k=8, min_overlap_frac=0.6,
    fine_descriptor="mind", coarse_descriptor="gradmag", fine_size=None,
):
    """Coarse-to-fine similarity search.

    Stage 1 scans the whole mirror x rotation x scale grid on a downsampled copy
    with a one-channel descriptor (cheap).  Stage 2 re-scores the top_k stage-1
    candidates at full resolution with the multi-channel MIND descriptor.  Stage 3
    refines rotation and scale locally.  The split exists because the full grid at
    full resolution is measured at ~1 s per point on this machine.
    """
    fscale = max(1.0, max(fixed.shape) / float(coarse_size))
    fc, fcm = _downscale(fixed, fixed_mask, fscale)
    mc, mcm = _downscale(moving, moving_mask, fscale)

    cd = DESCRIPTORS[coarse_descriptor]
    Fc = cd(fc, fcm)
    thetas = np.arange(theta_lo, theta_hi, coarse_dtheta)
    scales = np.exp(np.linspace(np.log(scale_lo), np.log(scale_hi), n_scales))
    cand = []
    for mir in mirrors:
        for th in thetas:
            for sc in scales:
                r = _eval_point(Fc, cd, fcm, mc, mcm, mir, th, sc, min_overlap_frac)
                if r is not None:
                    cand.append(r)
    if not cand:
        raise RuntimeError("coarse stage produced no candidate")
    cand.sort(key=lambda r: -r["sel"])
    coarse_best = dict(cand[0])
    n_coarse = len(cand)

    # stage 2 at (optionally reduced) full resolution with MIND
    if fine_size is not None:
        gscale = max(1.0, max(fixed.shape) / float(fine_size))
        ff, ffm = _downscale(fixed, fixed_mask, gscale)
        mf, mfm = _downscale(moving, moving_mask, gscale)
    else:
        gscale = 1.0
        ff, ffm, mf, mfm = fixed, fixed_mask, moving, moving_mask
    fd = DESCRIPTORS[fine_descriptor]
    Ff = fd(ff, ffm)
    fine = []
    for r in cand[:top_k]:
        o = _eval_point(Ff, fd, ffm, mf, mfm, r["mirror"], r["theta_deg"],
                        r["scale"], min_overlap_frac)
        if o is not None:
            fine.append(o)
    if not fine:
        raise RuntimeError("fine stage produced no candidate")
    fine.sort(key=lambda r: -r["sel"])
    best = dict(fine[0])

    far = [r["sel"] for r in fine
           if r["mirror"] != best["mirror"]
           or _angdiff(r["theta_deg"], best["theta_deg"]) > 10.0
           or abs(np.log(r["scale"] / best["scale"])) > np.log(1.10)]
    second = max(far) if far else 0.0
    best["second_score"] = float(second)
    best["margin"] = float(best["sel"] / second) if second > 1e-6 else float("inf")
    best["n_coarse"] = n_coarse
    best["n_fine"] = len(fine)
    best["coarse_rank_of_winner"] = int(
        min(range(len(cand)),
            key=lambda i: (cand[i]["mirror"] != best["mirror"],
                           _angdiff(cand[i]["theta_deg"], best["theta_deg"]),
                           abs(np.log(cand[i]["scale"] / best["scale"]))))
    )

    # stage 3: local refinement
    th0, sc0 = best["theta_deg"], best["scale"]
    for dth, dsc in [(coarse_dtheta / 3.0, 1.05), (coarse_dtheta / 9.0, 1.015)]:
        for th in th0 + np.array([-2, -1, 0, 1, 2]) * dth:
            for sc in sc0 * dsc ** np.array([-2, -1, 0, 1, 2]):
                o = _eval_point(Ff, fd, ffm, mf, mfm, best["mirror"], th, sc,
                                min_overlap_frac)
                if o is not None and o["sel"] > best["sel"]:
                    best.update({k: o[k] for k in
                                 ("score", "sel", "n_overlap", "theta_deg",
                                  "scale", "shift", "psr")})
        th0, sc0 = best["theta_deg"], best["scale"]

    best["fine_scale_factor"] = float(gscale)
    best["affine_fine"] = similarity_affine(best["mirror"], best["theta_deg"],
                                            best["scale"], best["shift"], mf.shape)
    # express the transform in ORIGINAL fixed/moving pixels
    S = np.diag([gscale, gscale, 1.0])
    Sinv = np.diag([1.0 / gscale, 1.0 / gscale, 1.0])
    best["affine"] = S @ best["affine_fine"] @ Sinv
    best["coarse_best"] = coarse_best
    best["_fine_images"] = (ff, ffm, mf, mfm)
    return best
