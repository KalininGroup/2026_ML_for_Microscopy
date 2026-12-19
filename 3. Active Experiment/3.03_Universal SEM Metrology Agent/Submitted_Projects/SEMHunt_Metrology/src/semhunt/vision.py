"""Small image routines shared by the task solvers (numpy and scipy only)."""
from __future__ import annotations

import os
import numpy as np
from scipy import ndimage as ndi


def robust_stats(img: np.ndarray) -> tuple[float, float]:
    """Median and noise sigma (from the median absolute deviation). Large images are read on every third pixel."""
    a = img[::3, ::3] if (img.ndim == 2 and img.size > 200_000) else img
    med = float(np.median(a))
    return med, float(1.4826 * np.median(np.abs(a - med)) + 1e-9)


def blobs(img: np.ndarray, thr: float, min_area: int = 4, bright: bool = True, smooth: float = 1.0) -> list[dict]:
    """Connected regions above (or below) ``thr`` in the smoothed image, with simple shape numbers.
    ``smooth=0`` takes ``img`` as already smoothed."""
    g = ndi.gaussian_filter(img.astype(np.float32), smooth) if smooth > 0 else img
    mask = g > thr if bright else g < thr
    lab, n = ndi.label(mask)
    out = []
    if n == 0:
        return out
    vs, us = np.nonzero(mask)
    li = lab[vs, us]
    area = np.bincount(li, minlength=n + 1).astype(float)
    su = np.bincount(li, weights=us, minlength=n + 1)
    sv = np.bincount(li, weights=vs, minlength=n + 1)
    sg = np.bincount(li, weights=g[vs, us], minlength=n + 1)
    sl = ndi.find_objects(lab)
    for i in np.nonzero(area[1:] >= min_area)[0]:
        s = sl[i]
        a = area[i + 1]
        h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
        out.append({"u": float(su[i + 1] / a), "v": float(sv[i + 1] / a), "area": float(a), "w": int(w), "h": int(h),
                    "fill": float(a / (w * h)), "aspect": float(max(w, h) / max(1, min(w, h))),
                    "mean": float(sg[i + 1] / a), "d_eq": float(2 * np.sqrt(a / np.pi)),
                    "edge": bool(s[0].start == 0 or s[1].start == 0 or s[0].stop == img.shape[0] or s[1].stop == img.shape[1])})
    return out


def radial_edges(img: np.ndarray, u0: float, v0: float, r_max: float, level: float, n_ang: int = 180,
                 inside_bright: bool = True, smooth: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """For each direction from (u0, v0): the radius at which the profile first crosses ``level`` going outward.

    Returns (angles, radii); radii are NaN where no crossing was found within ``r_max``.
    """
    ang = np.linspace(0, 2 * np.pi, n_ang, endpoint=False)
    rr = np.arange(0.0, r_max, 0.5)
    uu = u0 + np.outer(np.cos(ang), rr)
    vv = v0 + np.outer(np.sin(ang), rr)
    # work in the window that the rays cross (rays that leave the frame read its edge value, as before)
    pad = int(4 * smooth) + 2
    h, w = img.shape
    a0, a1 = max(int(v0 - r_max) - pad, 0), min(int(v0 + r_max) + pad + 2, h)
    b0, b1 = max(int(u0 - r_max) - pad, 0), min(int(u0 + r_max) + pad + 2, w)
    g = img[a0:a1, b0:b1].astype(np.float32)
    if smooth > 0:
        g = ndi.gaussian_filter(g, smooth)
    prof = ndi.map_coordinates(g, [np.clip(vv, 0, h - 1) - a0, np.clip(uu, 0, w - 1) - b0], order=1, mode="nearest")
    below = prof < level if inside_bright else prof > level
    radii = np.full(n_ang, np.nan)
    j = below.argmax(axis=1)                                  # first crossing along each ray
    ok = below.any(axis=1) & (j > 0)
    i = np.nonzero(ok)[0]
    a, b = prof[i, j[i] - 1], prof[i, j[i]]
    with np.errstate(divide="ignore", invalid="ignore"):
        radii[i] = np.where(a != b, rr[j[i] - 1] + 0.5 * (a - level) / (a - b), rr[j[i]])
    return ang, radii


def fit_circle(ang: np.ndarray, radii: np.ndarray, u0: float, v0: float, iters: int = 3, full: bool = False):
    """Least-squares circle through the edge points, with outlier rejection. Returns (u, v, r, rms)
    and, with ``full``, the fraction of all directions whose edge point lies on the circle."""
    ok = np.isfinite(radii)
    x = u0 + radii[ok] * np.cos(ang[ok])
    y = v0 + radii[ok] * np.sin(ang[ok])
    keep = np.ones(len(x), bool)
    cu, cv, r, rms = u0, v0, float(np.nanmedian(radii)), float("nan")
    for _ in range(iters):
        A = np.c_[2 * x[keep], 2 * y[keep], np.ones(keep.sum())]
        b = x[keep] ** 2 + y[keep] ** 2
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        cu, cv = float(sol[0]), float(sol[1])
        r = float(np.sqrt(max(sol[2] + cu * cu + cv * cv, 0)))
        res = np.hypot(x - cu, y - cv) - r
        rms = float(np.sqrt(np.mean(res[keep] ** 2)))
        keep = np.abs(res) < max(2.5 * rms, 0.75)
        if keep.sum() < 8:
            break
    if full:
        on = float((np.abs(res) < max(0.12 * r, 2.0)).sum()) / max(len(radii), 1)
        return cu, cv, r, rms, on
    return cu, cv, r, rms


def disc(img: np.ndarray, u0: float, v0: float, r_guess: float, bright: bool = True, smooth: float = 1.0) -> dict | None:
    """Center and radius [px] of a roughly round bright (or dark) object near (u0, v0), from its half-level outline.
    ``smooth`` [px] is the Gaussian smoothing before the outline is taken: a large object in a noisy frame needs
    more than the default, or noise inside it crosses the half level."""
    h, w = img.shape
    r_max = min(3.0 * r_guess + 10, max(h, w))
    R = int(2.6 * r_guess) + 2
    a0, a1, b0, b1 = max(int(v0) - R, 0), min(int(v0) + R + 2, h), max(int(u0) - R, 0), min(int(u0) + R + 2, w)
    win = img[a0:a1, b0:b1]
    yy, xx = np.ogrid[a0:a1, b0:b1]
    d2 = (xx - u0) ** 2 + (yy - v0) ** 2
    core = win[d2 < (0.5 * r_guess) ** 2]
    ring = win[(d2 > (1.8 * r_guess) ** 2) & (d2 < (2.6 * r_guess) ** 2)]
    if core.size < 4 or ring.size < 8:
        return None
    inside, outside = float(np.median(core)), float(np.median(ring))
    level = 0.5 * (inside + outside)
    cu, cv, r, rms = u0, v0, r_guess, float("nan")
    for _ in range(3):
        ang, rad = radial_edges(img, cu, cv, r_max, level, inside_bright=inside > outside, smooth=smooth)
        if np.isfinite(rad).sum() < 30:
            return None
        cu, cv, r, rms, on = fit_circle(ang, rad, cu, cv, full=True)
    return {"u": cu, "v": cv, "r": r, "rms": rms, "inside": inside, "outside": outside, "contrast": inside - outside,
            "found": float(np.isfinite(rad).mean()), "on_circle": on}


def disc_rim(img: np.ndarray, u0: float, v0: float, r_half: float, n_sec: int = 48, smooth: float = 2.0) -> dict | None:
    """Outline of a round object from the steepest fall of the radial profile in each angular sector.

    ``(u0, v0, r_half)`` is a first fit (for example the half-level outline of ``disc``). Returns the circle
    through the steepest-descent points: {u, v, r, rms}.
    """
    r_lo, r_hi = 0.6 * r_half, 1.6 * r_half + 6
    rr = np.arange(r_lo, r_hi, 0.5)
    n_ang = n_sec * 6
    ang = (np.arange(n_ang) + 0.5) * 2 * np.pi / n_ang
    uu = u0 + np.outer(np.cos(ang), rr)
    vv = v0 + np.outer(np.sin(ang), rr)
    h, w = img.shape
    inside = (uu >= 0) & (uu <= w - 1) & (vv >= 0) & (vv <= h - 1)
    pad = int(4 * smooth) + 2
    a0, a1 = max(int(v0 - r_hi) - pad, 0), min(int(v0 + r_hi) + pad + 2, h)
    b0, b1 = max(int(u0 - r_hi) - pad, 0), min(int(u0 + r_hi) + pad + 2, w)
    g = ndi.gaussian_filter(img[a0:a1, b0:b1].astype(np.float32), smooth)
    prof = ndi.map_coordinates(g, [np.clip(vv, 0, h - 1) - a0, np.clip(uu, 0, w - 1) - b0], order=1, mode="nearest")
    # one profile per sector (mean of its six rays), smoothed along the radius; its steepest fall, to a sub-sample
    P = ndi.gaussian_filter1d(prof.reshape(n_sec, 6, -1).mean(axis=1), 2.0, axis=1)
    D = np.gradient(P, axis=1)
    K = D.argmin(axis=1)
    good = inside.reshape(n_sec, 6, -1).all(axis=(1, 2)) & (K > 0) & (K < D.shape[1] - 1)
    si = np.nonzero(good)[0]
    if len(si) < 12:
        return None
    k = K[si]
    dm, d0, dp = D[si, k - 1], D[si, k], D[si, k + 1]
    den = dm - 2 * d0 + dp
    with np.errstate(divide="ignore", invalid="ignore"):
        off = np.where(den != 0, 0.5 * (dm - dp) / den, 0.0)
    sec_ang = ang.reshape(n_sec, 6).mean(axis=1)[si]
    sec_r = rr[k] + 0.5 * np.clip(off, -1, 1)
    cu, cv, r, rms = fit_circle(sec_ang, sec_r, u0, v0, iters=4)
    # the rim points as distances from the fitted center (for outlines that are polygons rather than circles)
    px, py = u0 + sec_r * np.cos(sec_ang), v0 + sec_r * np.sin(sec_ang)
    return {"u": cu, "v": cv, "r": r, "rms": rms, "sectors": len(sec_r), "radii": np.hypot(px - cu, py - cv), "angles": sec_ang,
            "slope": float(np.median(-d0))}                     # steepness of the rim: larger is sharper


def radial_power(img: np.ndarray, nbins: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Azimuthally averaged power spectrum of the Hann-windowed image. Returns (k [cycles/px], power)."""
    h, w = img.shape
    n = min(h, w)
    a = img[(h - n) // 2:(h - n) // 2 + n, (w - n) // 2:(w - n) // 2 + n].astype(np.float64)
    a = a - a.mean()
    win = np.hanning(n)
    a = a * win[:, None] * win[None, :]
    p = np.abs(np.fft.rfft2(a)) ** 2
    ky = np.fft.fftfreq(n)[:, None]
    kx = np.fft.rfftfreq(n)[None, :]
    k = np.hypot(kx, ky)
    edges = np.linspace(0, 0.5, nbins + 1)
    idx = np.clip(np.digitize(k.ravel(), edges) - 1, 0, nbins - 1)
    ok = k.ravel() <= 0.5
    s = np.bincount(idx[ok], p.ravel()[ok], nbins)
    c = np.bincount(idx[ok], minlength=nbins)
    return 0.5 * (edges[1:] + edges[:-1]), s / np.maximum(c, 1)


def blur_var_diff(img_a: np.ndarray, img_b: np.ndarray, k_lo: float = 0.012, snr: float = 4.0) -> tuple[float, dict]:
    """Per-axis blur variance of ``a`` minus that of ``b`` [px^2], for two frames of the same scene.

    The scene's spectrum cancels in the ratio of the two power spectra; what is left is the ratio of the
    transfer functions, exp(-(2 pi k)^2 (va - vb)) for small k. The white noise floor of each frame is
    taken from the top of its band and subtracted.
    """
    k, pa = radial_power(img_a)
    _, pb = radial_power(img_b)
    na, nb = float(np.median(pa[k > 0.42])), float(np.median(pb[k > 0.42]))
    sa, sb = pa - na, pb - nb
    use = (k >= k_lo) & (sa > snr * na) & (sb > snr * nb)
    # contiguous band from the low end: stop at the first bin that fails
    bad = np.nonzero(~use & (k >= k_lo))[0]
    if len(bad):
        use &= k < k[bad[0]]
    if use.sum() < 4:
        return float("nan"), {"bins": int(use.sum())}
    x = (2 * np.pi * k[use]) ** 2
    y = np.log(sa[use] / sb[use])
    wgt = np.sqrt(np.arange(1, use.sum() + 1))          # more modes in the outer bins
    A = np.c_[x, np.ones_like(x)] * wgt[:, None]
    sol, *_ = np.linalg.lstsq(A, y * wgt, rcond=None)
    return float(-sol[0]), {"bins": int(use.sum()), "k_hi": float(k[use][-1]), "intercept": float(sol[1])}


# ---- astigmatism from frames at several stigmator settings ----------------------------------------------------------

def _disc_otf_table(q_max: float = 80.0, n: int = 4001) -> tuple[np.ndarray, np.ndarray]:
    """Transfer function of the simulator's probe: a disc of radius 1 with weight 1 - r^2/4, against q = 2 pi k R."""
    from scipy.special import j0
    q = np.linspace(0.0, q_max, n)
    r = np.linspace(0.0, 1.0, 801)
    w = (1 - 0.25 * r * r) * r
    h = np.trapezoid(w[None, :] * j0(q[:, None] * r[None, :]), r, axis=1) / np.trapezoid(w, r)
    return q, h


_OTF = None


def disc_otf2(q: np.ndarray) -> np.ndarray:
    global _OTF
    if _OTF is None:
        _OTF = _disc_otf_table()
    return np.interp(q, _OTF[0], _OTF[1], right=0.0) ** 2


def astig_fit(frames: list[np.ndarray], stigs: list[tuple[float, float]], c_px: float, spot_px: float = 0.0,
              a_max: float = 0.75, n_modes: int = 4000, k_max: float = 0.45, sel: float = 18.0, logdet: float = 1.0,
              grid_modes: int = 500, at: list | None = None) -> dict:
    """Hidden astigmatism vector A0 from frames of one scene taken at stigmator settings ``stigs``.
    ``at``: trial vectors whose misfit is returned as well (``cost_at``; diagnosis).

    At focus the probe is a disc of radius R_i = c_px * |A0 + s_i| pixels. Each Fourier mode of the scene is
    attenuated by the disc's transfer function, so for a trial A0 the scene power of a mode follows from the
    frames by least squares and the misfit tells how well the trial explains all frames together.
    """
    n = len(frames)
    h, w = frames[0].shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    ky = np.fft.fftfreq(h)[:, None]
    kx = np.fft.rfftfreq(w)[None, :]
    k = np.hypot(kx, ky)
    from scipy import fft as sfft
    P = np.stack([np.abs(sfft.rfft2((f - f.mean()) * win, workers=4)) ** 2 for f in frames])
    hi = (k > 0.42)
    N = np.array([np.median(p[hi]) / np.log(2) for p in P])
    band = (k > 0.008) & (k < k_max)
    tot = (P - N[:, None, None]).max(axis=0)
    tot[~band] = 0
    flat = tot.ravel()
    idx = np.argpartition(flat, -n_modes)[-n_modes:]
    idx = idx[np.argsort(flat[idx])[::-1]]
    idx = idx[flat[idx] > sel * N.max()]
    if len(idx) < 30:
        return {"ok": False, "modes": int(len(idx))}
    kk = 2 * np.pi * k.ravel()[idx]
    D = P.reshape(n, -1)[:, idx] - N[:, None]                # (n, modes)
    S = np.asarray(stigs, float)

    def radii(a):
        g = c_px * np.hypot(a[0] + S[:, 0], a[1] + S[:, 1])
        g = g * (1 + (g / 48.0) ** 1.5)
        return np.hypot(g, spot_px)

    Nn = N[:, None]

    def cost(a):
        if a[0] * a[0] + a[1] * a[1] > a_max * a_max + 1e-9:     # outside the range that is searched
            return 1e6 * (a[0] * a[0] + a[1] * a[1])
        # power of a mode in frame i: |S|^2 H_i + N_i, variance N_i^2 + 2 |S|^2 H_i N_i (a constant signal in white noise)
        H = disc_otf2(kk[None, :] * radii(a)[:, None])       # (n, modes)
        S2 = np.maximum((H * D).sum(0) / np.maximum((H * H).sum(0), 1e-12), 0.0)
        for _ in range(2):
            var = Nn * Nn + 2 * S2[None, :] * H * Nn
            S2 = np.maximum((H * D / var).sum(0) / np.maximum((H * H / var).sum(0), 1e-30), 0.0)
        var = Nn * Nn + 2 * S2[None, :] * H * Nn
        return float((((D - S2[None, :] * H) ** 2) / var + logdet * np.log(var / (Nn * Nn))).sum() / D.size)

    # grid of 0.05 over the disc |A0| <= a_max, all trial points at once, on every m-th mode (500 at most):
    # (points, frames, modes). The two best separate grid points are then refined on all modes.
    g = np.arange(-a_max, a_max + 1e-9, 0.05)
    gx, gy = np.meshgrid(g, g, indexing="ij")
    ins = gx * gx + gy * gy <= a_max * a_max
    pts = np.c_[gx[ins], gy[ins]]
    st = max(1, int(np.ceil(len(idx) / grid_modes)))
    kg, Dg = kk[::st].astype(np.float32), D[:, ::st].astype(np.float32)
    Nb = Nn[None].astype(np.float32)
    disc_otf2(np.zeros(1))                                    # builds the table on first use
    q_tab, h_tab = _OTF
    h2 = (h_tab ** 2).astype(np.float32)
    dq = float(q_tab[1] - q_tab[0])
    costs = np.empty(len(pts))
    for i0 in range(0, len(pts), 128):
        q = pts[i0:i0 + 128]
        rad = c_px * np.hypot(q[:, 0, None] + S[None, :, 0], q[:, 1, None] + S[None, :, 1])
        rad = np.hypot(rad * (1 + (rad / 48.0) ** 1.5), spot_px).astype(np.float32)   # (points, frames)
        x = np.minimum(kg[None, None, :] * rad[:, :, None] / dq, len(h2) - 1.001)
        i = x.astype(np.int32)
        f = x - i
        H = h2[i] * (1 - f) + h2[i + 1] * f                     # squared transfer function, read from the table
        S2 = np.maximum((H * Dg[None]).sum(1) / np.maximum((H * H).sum(1), 1e-12), 0.0)
        for _ in range(2):
            var = Nb * Nb + 2 * S2[:, None, :] * H * Nb
            S2 = np.maximum((H * Dg[None] / var).sum(1) / np.maximum((H * H / var).sum(1), 1e-30), 0.0)
        var = Nb * Nb + 2 * S2[:, None, :] * H * Nb
        costs[i0:i0 + 128] = (((Dg[None] - S2[:, None, :] * H) ** 2) / var + logdet * np.log(var / (Nb * Nb))).sum(axis=(1, 2)) / Dg.size
    order = np.argsort(costs)
    starts = [pts[order[0]]]
    for j in order[1:40]:
        if np.hypot(*(pts[j] - starts[0])) > 0.12:
            starts.append(pts[j])
            break
    from scipy.optimize import minimize
    best = (np.inf, None)
    for b0 in starts:
        res = minimize(cost, b0, method="Nelder-Mead", options={"xatol": 2e-4, "fatol": 1e-8, "maxiter": 120,
                                                                 "initial_simplex": [b0, b0 + (0.03, 0), b0 + (0, 0.03)]})
        c0 = cost(b0)
        cand = (float(res.fun), res.x) if res.fun <= c0 else (c0, np.array(b0))
        if cand[0] < best[0]:
            best = cand
    a = np.asarray(best[1], float)
    res = type("R", (), {"fun": best[0]})
    out = {"ok": True, "A0": [float(a[0]), float(a[1])], "cost": float(min(res.fun, best[0])), "modes": int(len(idx)),
           "radii": radii(a).tolist()}
    if at:
        out["cost_at"] = [cost(np.asarray(q, float)) for q in at]
        out["starts"] = [[float(q[0]), float(q[1])] for q in starts]
    return out


def isolated_spots(img: np.ndarray, r_px: float, n: int = 12, smooth: float | None = None) -> list[dict]:
    """Compact bright spots of radius about ``r_px`` that stand alone on a quiet background.

    Score = (mean inside the disc - median of the ring around it) / (noise + spread of the ring): a spot on
    plain ground scores high; a patch of a textured or larger bright area has a bright or busy ring and does not.
    """
    f = int(r_px // 1.6)
    if f >= 2 and smooth is None:
        # a large spot is searched in the image averaged over f x f blocks (its radius is then 1.6 to 3.2 blocks)
        h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
        small = img[:h, :w].astype(np.float32).reshape(h // f, f, w // f, f).mean(axis=(1, 3))
        out = isolated_spots(small, r_px / f, n=n, smooth=max(0.5 * r_px / f, 0.7))
        for b in out:
            b["u"], b["v"] = b["u"] * f + 0.5 * (f - 1), b["v"] * f + 0.5 * (f - 1)
        return out
    a = img.astype(np.float32)
    med, sig = robust_stats(a)
    r = max(r_px, 1.0)
    g = ndi.gaussian_filter(a, smooth if smooth is not None else max(0.5 * r, 0.7))
    peak = (g == ndi.maximum_filter(g, size=int(2 * np.ceil(2.5 * r) + 1))) & (g > med + 3 * sig / max(r, 1.0))
    vs, us = np.nonzero(peak)
    R = int(np.ceil(3.2 * r)) + 1
    ok = (us >= R) & (vs >= R) & (us < a.shape[1] - R) & (vs < a.shape[0] - R)
    vs, us = vs[ok], us[ok]
    if len(vs) == 0:
        return []
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    d = np.hypot(xx, yy)
    core, ring = d <= r, (d >= 1.8 * r) & (d <= 3.2 * r)
    # all peaks at once: the pixels of each peak's core and ring
    cv = a[vs[:, None] + yy[core][None, :], us[:, None] + xx[core][None, :]]
    rv = a[vs[:, None] + yy[ring][None, :], us[:, None] + xx[ring][None, :]]
    cm = cv.mean(axis=1)
    rm = np.median(rv, axis=1)
    spread = 1.4826 * np.median(np.abs(rv - rm[:, None]), axis=1)
    hi = (rv > rm[:, None] + 4 * sig).mean(axis=1)               # share of the ring that is bright too
    score = (cm - rm) / (sig / np.sqrt(core.sum()) + spread + 0.25 * sig) * (1.0 - np.minimum(1.0, 4 * hi))
    order = np.argsort(-score, kind="stable")[:n]
    return [{"u": float(us[i]), "v": float(vs[i]), "score": float(score[i]), "core": float(cm[i]), "ring": float(rm[i]),
             "ring_bright": float(hi[i])} for i in order]


# ---- outline of the simulator's ball: an icosphere, not a sphere --------------------------------------------------

def icosphere_vertices(detail: int = 2) -> np.ndarray:
    """Vertices of three.js ``IcosahedronGeometry(1, detail)``: each face of the icosahedron split into
    (detail + 1)^2 triangles and pushed onto the unit sphere."""
    t = (1 + 5 ** 0.5) / 2
    v = np.array([[-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0], [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
                  [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1]], float)
    faces = np.array([0, 11, 5, 0, 5, 1, 0, 1, 7, 0, 7, 10, 0, 10, 11, 1, 5, 9, 5, 11, 4, 11, 10, 2, 10, 7, 6, 7, 1, 8,
                      3, 9, 4, 3, 4, 2, 3, 2, 6, 3, 6, 8, 3, 8, 9, 4, 9, 5, 2, 4, 11, 6, 2, 10, 8, 6, 7, 9, 8, 1]).reshape(-1, 3)
    n = detail + 1
    pts = []
    for a, b, c in v[faces]:
        for i in range(n + 1):
            for j in range(n + 1 - i):
                pts.append(a + (b - a) * (i / n) + (c - a) * (j / n))
    p = np.array(pts)
    p /= np.linalg.norm(p, axis=1)[:, None]
    return np.unique(np.round(p, 9), axis=0)


_ICO = {}


def icosphere_outlines(detail: int = 2, n_tilt: int = 361, n_phi: int = 720) -> tuple[np.ndarray, np.ndarray]:
    """Top-view outline radius of the unit icosphere against azimuth, for tilts rx about the x axis.

    The simulator places the ball with Euler angles (rx, ry, 0) in order YXZ: a tilt rx about x followed by a
    rotation about the viewing axis, which only turns the outline. Returns (tilts [rad], rho[tilt, phi]).
    """
    key = (detail, n_tilt, n_phi)
    if key in _ICO:
        return _ICO[key]
    from scipy.spatial import ConvexHull
    v = icosphere_vertices(detail)
    tilts = np.linspace(0, np.pi, n_tilt)
    phi = (np.arange(n_phi) + 0.5) * 2 * np.pi / n_phi
    dx, dz = np.cos(phi), np.sin(phi)
    rho = np.zeros((n_tilt, n_phi))
    for k, a in enumerate(tilts):
        y = v[:, 1] * np.cos(a) - v[:, 2] * np.sin(a)
        z = v[:, 1] * np.sin(a) + v[:, 2] * np.cos(a)
        q = np.c_[v[:, 0], z]                              # top view: the (x, z) plane
        h = q[ConvexHull(q).vertices]
        p0, p1 = h, np.roll(h, -1, axis=0)
        e = p1 - p0
        # ray from the origin along (dx, dz) meets the line through p0 with direction e at distance cross(p0, e) / cross(d, e)
        num = p0[:, 0] * e[:, 1] - p0[:, 1] * e[:, 0]
        den = dx[:, None] * e[None, :, 1] - dz[:, None] * e[None, :, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            tt = np.where(den > 1e-12, num[None, :] / den, np.inf)
        rho[k] = np.where(tt > 0, tt, np.inf).min(axis=1)
        del y
    _ICO[key] = (tilts, rho)
    return _ICO[key]


def _ico_search(rho, idx0, c, s_, r, tilt_idx, shifts):
    """Best (residual, tilt index, shift, solution) of r = scale * outline + du cos + dv sin over the given grid."""
    n_phi = rho.shape[1]
    best = (np.inf, None)
    for k in tilt_idx:
        m = rho[k][(idx0[None, :] - shifts[:, None]) % n_phi]           # (shifts, n) model radii of the unit ball
        A = np.stack([m, np.broadcast_to(c, m.shape), np.broadcast_to(s_, m.shape)], axis=2)
        AtA = np.einsum("sni,snj->sij", A, A)
        Atb = np.einsum("sni,n->si", A, r)
        sol = np.linalg.solve(AtA, Atb[:, :, None])[:, :, 0]
        res = ((np.einsum("sni,si->sn", A, sol) - r[None, :]) ** 2).sum(1)
        j = int(np.argmin(res))
        if res[j] < best[0]:
            best = (float(res[j]), (int(k), int(shifts[j]), sol[j].copy()))
    return best


def fit_icosphere(angles: np.ndarray, radii: np.ndarray, detail: int = 2, clip: float = 3.0) -> dict:
    """Radius of the ball whose polygonal outline best explains the rim radii measured at ``angles`` (image azimuth).

    For a tilt and an in-plane turn the measured radii are fitted with scale * outline + a small shift of the
    center; the best combination gives the scale, which is the ball's true radius in the units of ``radii``.
    The search is coarse (1 deg of tilt, 1.5 deg of turn) and then fine around the best; rim points that do not fit
    (a speck on the rim, a noisy sector) are dropped once and the fine search repeated.
    """
    tilts, rho = icosphere_outlines(detail)
    n_t, n_phi = rho.shape
    ang = np.mod(np.asarray(angles, float), 2 * np.pi)
    r = np.asarray(radii, float)
    keep = np.isfinite(r)
    used = None
    for rnd in range(2):
        a_, r_ = ang[keep], r[keep]
        idx0 = np.floor(a_ / (2 * np.pi) * n_phi).astype(int) % n_phi
        c, s_ = np.cos(a_), np.sin(a_)
        if rnd == 0:
            # coarse: scale only (the center comes from a circle fit, so the shift terms are small), for every
            # second tilt and every 1.5 deg of turn at once: residual = r.r - (m.r)^2 / (m.m)
            ti, shifts = np.arange(0, n_t, 2), np.arange(0, n_phi, 3)
            M = rho[ti][:, (idx0[None, :] - shifts[:, None]) % n_phi]        # (tilts, shifts, points)
            mr, mm = M @ r_, (M * M).sum(axis=2)
            res0 = float(r_ @ r_) - mr * mr / mm
            a, b = np.unravel_index(int(np.argmin(res0)), res0.shape)
            k, sh = int(ti[a]), int(shifts[b])
        res, (k, sh, sol) = _ico_search(rho, idx0, c, s_, r_, [q % n_t for q in range(k - 3, k + 4)], np.arange(sh - 5, sh + 6) % n_phi)
        model = sol[0] * rho[k][(idx0 - sh) % n_phi] + sol[1] * c + sol[2] * s_
        d = r_ - model
        used = int(keep.sum())
        if rnd == 0:
            mad = 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-9
            bad = np.abs(d) > clip * mad
            if not bad.any() or bad.sum() > 0.3 * len(d):
                break
            kk = np.nonzero(keep)[0]
            keep[kk[bad]] = False
    # the same points fitted with a plain circle: says whether the outline is polygonal at all
    a_, r_ = ang[keep], r[keep]
    B = np.c_[np.ones_like(a_), np.cos(a_), np.sin(a_)]
    cs, *_ = np.linalg.lstsq(B, r_, rcond=None)
    rms_c = float(np.sqrt(np.mean((r_ - B @ cs) ** 2)))
    return {"r": float(sol[0]), "du": float(sol[1]), "dv": float(sol[2]), "tilt": float(tilts[k]), "turn": float(sh * 2 * np.pi / n_phi),
            "rms": float(np.sqrt(res / max(used, 1))), "used": used, "n": int(len(r)), "mean_outline": float(rho[k].mean()),
            "r_circle": float(cs[0]), "rms_circle": rms_c}


def snap(value: float, step: float, window: float) -> float:
    """``value`` moved to the nearest multiple of ``step`` when it lies within ``window`` of one, else unchanged.

    The public page draws each size of a specimen with ``par(rng, name, lo, hi, q)``, which rounds to a step q
    whatever range a task sets (ball diameter 0.1 um, patch side 1 um, cone angle 0.1 deg). A measurement that lands
    well inside the step is therefore that grid value. Confirmed on the server with bracketing practice answers
    (scripts/probe.py): the truth was the snapped value in 6 of 6 particle-size sessions.

    ``SEMHUNT_SNAP=0`` switches every rounding off, to see what the measurements are worth without it."""
    if os.environ.get("SEMHUNT_SNAP", "1") == "0":
        return float(value)
    g = round(value / step) * step
    return float(g) if abs(value - g) <= window else float(value)
