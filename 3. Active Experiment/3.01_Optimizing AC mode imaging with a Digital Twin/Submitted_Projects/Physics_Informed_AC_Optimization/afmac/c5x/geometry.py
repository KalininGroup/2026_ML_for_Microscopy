"""Geometric tip analysis: dilation forward model, 1-D blind tip reconstruction per scan line,
synthetic surfaces for testing, and an apex-radius fit.

Conventions (Villarrubia 1997):
  image  I(x) = max_d [ S(x - d) + P(d) ]          (dilation; P <= 0, P(0) = 0, P = -tip height)
  erosion S_r(x) = min_d [ I(x + d) - P(d) ]        (S_r >= S where the tip touched)
Any tip reconstructed by the blind algorithm is an OUTER bound (P_est >= P_true, i.e. blunter
or equal) when the noise threshold covers the noise; it equals the true tip only where the
surface has features sharper than the tip. Hence the radius fitted to it is an upper bound
under these assumptions and is reported as such.

The 1-D version works on each scan line separately: lines are internally consistent, while
line-to-line offsets (drift, vibration, line levelling) would corrupt a 2-D reconstruction.
The twin's tip is axially symmetric (sphere + cone), so a line cross-section is the profile.
"""
from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------ tip model
def tip_profile(R, half_angle_deg, pixel, m):
    """P(u) for u = -m..m pixels, sphere of radius R ending tangentially in a cone."""
    u = np.abs(np.arange(-m, m + 1) * pixel)
    th = np.radians(half_angle_deg)
    u0 = R * np.cos(th)
    t = np.where(u <= u0, R - np.sqrt(np.maximum(R ** 2 - u ** 2, 0)), R * (1 - np.sin(th)) + (u - u0) / np.tan(th))
    return -t


def tip_2d(R, half_angle_deg, pixel, m):
    yy, xx = np.mgrid[-m:m + 1, -m:m + 1] * pixel
    u = np.hypot(xx, yy)
    th = np.radians(half_angle_deg)
    u0 = R * np.cos(th)
    t = np.where(u <= u0, R - np.sqrt(np.maximum(R ** 2 - u ** 2, 0)), R * (1 - np.sin(th)) + (u - u0) / np.tan(th))
    return -t


def dilate1(S, P):
    m = (P.size - 1) // 2
    Sp = np.pad(S, m, mode="edge")
    W = np.lib.stride_tricks.sliding_window_view(Sp, P.size)        # W[x, j] = S(x - m + j)
    return (W + P[::-1][None, :]).max(axis=1)                       # d = m - j


def erode1(I, P):
    m = (P.size - 1) // 2
    Ip = np.pad(I, m, mode="constant", constant_values=np.inf)
    W = np.lib.stride_tricks.sliding_window_view(Ip, P.size)        # I(x + d), d = j - m
    return (W - P[None, :]).min(axis=1)


# --------------------------------------------------------- blind reconstruction
def blind_tip_1d(lines, m, thresh, iters=4):
    """Villarrubia's blind refinement in 1-D, intersected over all lines.

    lines: list of 1-D height profiles (same pixel). Returns P (2m+1,) with P(0) = 0, P <= 0.
    For each image point x0 the tip can touch only at offsets d where the eroded surface
    reaches it; for those d the image bounds P(e) <= max_d [I(x0 - d + e) - I(x0) + P(d)] + thresh."""
    k = 2 * m + 1
    P = np.zeros(k)
    # initial estimate: at an image local maximum the apex touches, so
    # P(e) <= I(x0 - e) - I(x0) + thresh  (reflected tip; symmetric tips are unaffected)
    for I in lines:
        I = np.asarray(I, float)
        for x0 in range(m, I.size - m):
            w = I[x0 - 1: x0 + 2]
            if I[x0] >= w.max():
                P = np.minimum(P, I[x0 - m: x0 + m + 1][::-1] - I[x0] + thresh)
    P = np.minimum(P, 0.0)
    P[m] = 0.0
    for _ in range(iters):
        before = P.copy()
        for I in lines:
            I = np.asarray(I, float)
            n = I.size
            if n < k + 2:
                continue
            Sr = erode1(I, P)
            Ipad = np.pad(I, 2 * m, mode="constant", constant_values=-np.inf)
            Srp = np.pad(Sr, m, mode="constant", constant_values=np.inf)
            for x0 in range(m, n - m):
                I0 = I[x0]
                # candidate contact offsets d in [-m, m]: S_r(x0 - d) >= I0 - P(d) - thresh
                Srw = Srp[x0: x0 + k][::-1]          # index j -> d = j - m : S_r(x0 - d)
                D = Srw >= I0 - P - thresh
                if not D.any() or D.all() and False:
                    continue
                ds = np.nonzero(D)[0] - m
                # bound for every e: max over d in D of I(x0 - d + e) - I0 + P(d)
                e = np.arange(-m, m + 1)
                vals = Ipad[(2 * m + x0 - ds)[:, None] + e[None, :]] + P[ds + m][:, None]
                bound = vals.max(axis=0) - I0 + thresh
                bound[~np.isfinite(bound)] = np.inf
                P = np.minimum(P, bound)
                P[m] = 0.0
        if np.allclose(P, before):
            break
    return np.minimum(P, 0.0)


def fit_apex(P, pixel, depth):
    """Least-squares t = u^2 / (2 R) through the apex, using points with t <= depth.
    Returns dict(R, n, informative). n < 2 points or a non-positive curvature = no constraint."""
    m = (P.size - 1) // 2
    u = np.arange(-m, m + 1) * pixel
    t = -P
    sel = (t <= depth) & (u != 0)
    # only the connected region around the apex (stop at the first point past depth on each side)
    keep = np.zeros_like(sel)
    for sgn in (1, -1):
        j = m + sgn
        while 0 <= j < P.size and t[j] <= depth:
            keep[j] = True
            j += sgn
    sel &= keep
    if sel.sum() < 2:
        return dict(R=float("nan"), n=int(sel.sum()), informative=False)
    c = float(np.sum(u[sel] ** 2 * t[sel]) / np.sum(u[sel] ** 4))
    R = 1 / (2 * c) if c > 0 else float("inf")
    return dict(R=float(R), n=int(sel.sum()), informative=bool(np.isfinite(R)))


def fit_sphere_cone(P, pixel, thresh, depth=6.0):
    """Least-squares sphere-cone (R, half-angle) fit to the reconstructed tip down to ``depth``
    nm. The reconstruction is an outer bound that can sit up to ``thresh`` above the true tip,
    so thresh/2 is added back. A grid search keeps it robust (R 1-500 nm, 5-60 deg)."""
    m = (P.size - 1) // 2
    t = -np.asarray(P, float)              # outer bound: t_est <= t_true, so R_fit >= R (upper bound)
    t[m] = 0.0
    sel = t <= depth
    if sel.sum() < 5 or np.ptp(t[sel]) < 2 * thresh:
        return dict(R=float("nan"), half_angle=float("nan"), informative=False, n=int(sel.sum()))
    Rs = np.exp(np.linspace(np.log(1.0), np.log(500.0), 90))
    ths = np.arange(5, 61, 2.5)
    best = (np.inf, None, None)
    for th in ths:
        for R in Rs:
            r = -tip_profile(R, th, pixel, m)[sel] - t[sel]
            e = float(np.mean(r ** 2))
            if e < best[0]:
                best = (e, R, th)
    e, R, th = best
    edge = R >= Rs[-2] or R <= Rs[1]
    return dict(R=float(R), half_angle=float(th), rms=float(np.sqrt(e)), n=int(sel.sum()),
                informative=bool(not edge and np.sqrt(e) < max(thresh, 0.3)))


def bound_from_image(img, pixel, noise=None, m=12, iters=3, max_lines=24, k_noise=6.0):
    """Inference-time geometric analysis of a Height image (rows = scan lines, nm).

    Each line is levelled by a linear fit only (no 2-D levelling). The threshold is
    ``k_noise`` x the robust noise (trace-retrace), at least 0.1 nm: the initial bound takes a
    minimum over many local maxima, so a few-sigma threshold is not enough."""
    rows = [np.asarray(r, float) for r in img if np.isfinite(r).sum() > 2 * m + 4][:max_lines]
    if not rows:
        return dict(R=float("nan"), informative=False, reason="no usable lines")
    lv = []
    for r in rows:
        x = np.arange(r.size)
        ok = np.isfinite(r)
        a, b = np.polyfit(x[ok], r[ok], 1)
        lv.append(np.where(ok, r - (a * x + b), np.nanmedian(r)))
    thresh = max(k_noise * (noise or 0.0), 0.1)
    P = blind_tip_1d(lv, m, thresh, iters=iters)
    fit = fit_sphere_cone(P, pixel, thresh)
    fit.update(P=P.tolist(), thresh=thresh, pixel=pixel, m=m, lines_used=len(lv))
    return fit


# ----------------------------------------------------------- synthetic surfaces
def synthetic(kind, n=64, pixel=1.5625, rng=None, rough=1.0, corr=1.0):
    rng = rng or np.random.default_rng(0)
    x = np.arange(n) * pixel
    if kind == "flat":
        return np.zeros(n)
    if kind == "spikes":          # TipCheck-like: sharp cones every 20 nm, 15 nm high
        s = np.zeros(n)
        for c in np.arange(10, n * pixel, 20.0):
            s = np.maximum(s, 15 - 15 * np.abs(x - c) / 1.5)
        return s
    if kind == "particles":       # spheres of 3 nm radius
        s = np.zeros(n)
        for c in np.arange(12, n * pixel, 30.0):
            s = np.maximum(s, np.where(np.abs(x - c) < 3, np.sqrt(np.maximum(9 - (x - c) ** 2, 0)) + 3, 0))
        return s
    if kind == "sine":
        return 5 * np.sin(2 * np.pi * x / 50)
    if kind == "steps":           # 10 nm steps, 85 deg walls
        return np.where((x % 60) < 30, 10.0, 0.0)
    if kind == "rough":           # gaussian random field (rms ``rough`` nm, correlation ``corr`` nm)
        w = rng.normal(size=n + 40)
        k = np.exp(-0.5 * (np.arange(-20, 21) * pixel / max(corr, 0.3)) ** 2)
        s = np.convolve(w, k / np.sqrt(np.sum(k ** 2)), mode="valid")[:n]
        return rough * s
    raise ValueError(kind)
