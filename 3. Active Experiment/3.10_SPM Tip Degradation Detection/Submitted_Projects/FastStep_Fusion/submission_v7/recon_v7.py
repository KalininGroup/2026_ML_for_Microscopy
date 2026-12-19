# -*- coding: utf-8 -*-
"""recon_v7: post-scan tip-radius and surface reconstruction for challenge 3.10.

Deterministic, post-scan (finalize-time) module.  NumPy/SciPy-only for the
reconstruction itself; the v6 raw radius curve uses the existing v6 radius
models (joblib/sklearn) through :func:`raw_radius_curve`, or can be supplied
by the caller as ``P_raw`` so this file also runs without sklearn.

Pipeline
--------
radius
  1. P(y): v6 per-line radius curve (HistGBDT on centred lr/sharp/zstd windows).
  2. P_s = rolling median of P (window 21).
  3. Fit a shape-constrained, monotone "sharp -> ramp -> plateau" model to P_s:
         P_s(y) ~ c + d * g(y; yc, yp),
     g = 0 for y < yc, linear clip((y-yc)/(yp-yc),0,1) for yc <= y < yp, 1 after
     (step when yp == yc), d >= 0, yc in [103, 980] (spec onset is 103..921;
     the upper bound is relaxed because the centred-window curve changes
     earlier/later than truth). Candidates are evaluated in closed form by
     least squares (vectorised), coarse grid then local refinement.
  4. R7(y) = clip(c + d * g(y), 2, 80): monotone, keeps the v6 curve's own
     amplitude. When d ~ 0 (no reliable rise) this keeps the conditional-mean
     level c rather than collapsing to 2 nm.
surface
  1. level_image (row-offset removal by cumulative median row difference,
     robust quadratic column flattening) as in the baseline.
  2. Erosion (Villarrubia tip deconvolution) with per-source-row cone-sphere
     kernels, depth 12 nm, half-angle 15 deg.
     * Radii are rounded to the baseline 1.25 ladder (1.10/1.15 gave <=0.1 nm
       change and were ~2x slower).
     * Radius used for erosion is the shape-fit R7 only when the predicted
       class (argmax of final class_probs[1:]) is 1 or 2 AND the shape fit is
       reliable (r2 >= 0.4); otherwise a time-constant kernel at the median
       raw v6 curve level is used (one kernel run, fast; equivalent to v6's
       noisy per-row radii for constant-kernel classes 3/4).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter
from numpy.lib.stride_tricks import sliding_window_view

R0 = 2.0
RMAX = 80.0
MIN_ONSET = 103
MAX_ONSET = 980
SHAPE_R2_MIN = 0.4
QUANT_RATIO = 1.25
EROSION_DEPTH_NM = 12.0
HALF_ANGLE_DEG = 15.0
SMOOTH_W = 21


# --------------------------------------------------------------------------- #
# radius
# --------------------------------------------------------------------------- #
def smooth_curve(P, w=SMOOTH_W):
    """Centred rolling median with truncated windows at the edges (pandas-compatible)."""
    P = np.asarray(P, dtype=np.float64)
    w = int(w); h = w // 2; n = len(P)
    out = median_filter(P, size=w, mode="nearest")
    for i in range(min(h, n)):
        out[i] = np.median(P[:min(n, i + h + 1)])
        out[n - 1 - i] = np.median(P[max(0, n - 1 - i - h):])
    return out


def _lsq_shape(p, yy, ycs, yps):
    """Closed-form LS fit of p ~ c + d*g for every candidate (yc, yp); d >= 0."""
    ycs = np.asarray(ycs, float)[:, None]
    yps = np.asarray(yps, float)[:, None]
    yy1 = yy[None, :]
    m = p.size
    pm = float(p.mean())
    step = yps <= ycs + 1e-9
    g = np.where(step, (yy1 >= ycs).astype(float),
                 np.clip((yy1 - ycs) / np.maximum(yps - ycs, 1e-9), 0.0, 1.0))
    gm = g.mean(axis=1)
    pg = (g @ p) / m
    pg2 = (g * g).mean(axis=1)
    var = pg2 - gm * gm
    d = np.where(var > 1e-9, (pg - pm * gm) / np.maximum(var, 1e-9), 0.0)
    d = np.maximum(d, 0.0)
    c = pm - d * gm
    resid = p[None, :] - (c[:, None] + d[:, None] * g)
    sse = np.sum(resid * resid, axis=1)
    k = int(np.argmin(sse))
    return float(sse[k]), float(ycs[k, 0]), float(yps[k, 0]), float(c[k]), float(d[k])


def fit_shape_curve(P, min_on=MIN_ONSET, max_on=MAX_ONSET):
    """Fit P_s(y) ~ c + d*g(y; yc, yp), monotone ramp/step. Returns dict."""
    P = np.asarray(P, dtype=np.float64)
    Ps = smooth_curve(P)
    n = len(P)
    y = np.arange(n, dtype=float)
    p = Ps[min_on:]; yy = y[min_on:]
    ss_tot = float(np.sum((p - p.mean()) ** 2))
    yc_grid = np.arange(min_on, max_on + 1, 24.0)
    dur_grid = (0, 12, 32, 64, 128, 224, 352, 512, 768, 1024)
    best = (np.inf, None)
    for dur in dur_grid:
        yps = np.where(dur == 0, yc_grid, np.minimum(float(n), yc_grid + dur))
        r = _lsq_shape(p, yy, yc_grid, yps)
        if r[0] < best[0]:
            best = (r[0], r[1:])
    sse0, (yc0, yp0, c0, d0) = best
    d_best = max(0.0, yp0 - yc0)
    ycs = np.arange(max(min_on, yc0 - 24), min(max_on, yc0 + 24) + 1, 3.0)
    for dur in (0, d_best, d_best - 12, d_best + 12, d_best * 0.6, d_best * 1.5, 1024):
        yps = np.where(dur <= 0, ycs, np.minimum(float(n), ycs + max(0.0, dur)))
        r = _lsq_shape(p, yy, ycs, yps)
        if r[0] < best[0]:
            best = (r[0], r[1:])
    sse, (yc, yp, c, d) = best
    yc = int(round(yc)); yp = int(round(max(yp, yc)))
    return dict(yc=yc, yp=yp, c=float(c), d=float(d),
                r2=float(1.0 - sse / max(ss_tot, 1e-12)), plateau=float(c + d))


def shape_curve(n, yc, yp, min_on=MIN_ONSET):
    """Monotone shape g in [0,1]: step (yp<=yc) or ramp yc->yp."""
    y = np.arange(n, dtype=float)
    if yp <= yc:
        g = (y >= yc).astype(float)
    else:
        g = np.clip((y - yc) / float(yp - yc), 0.0, 1.0)
    g[:min_on] = 0.0
    return g


def radius_from_curve(P_raw, r0=R0, clip_max=RMAX):
    """Return (R7, shape_info) from a raw per-line radius curve P_raw."""
    P = np.asarray(P_raw, dtype=np.float64)
    n = len(P)
    sh = fit_shape_curve(P)
    g = shape_curve(n, sh["yc"], sh["yp"])
    # shape-model curve: baseline c, rise d (clip(c + d*g) at [r0, clip_max]).
    # When the fit finds no reliable rise (d ~ 0), this keeps c (the curve's own
    # conditional-mean level) instead of collapsing to r0.
    E = sh["c"] + sh["d"] * g
    R = np.clip(E, r0, clip_max)
    sh = dict(sh, g=g)
    return R, sh


def raw_radius_curve(lr, sharp, zstd, pitch):
    """v6-compatible per-line raw radius curve (ensemble of exported radius_v1 + radius_v2).

    NumPy/SciPy-only: radius_features_numpy + exported HistGBDT npz (hgb_fast); no PyTorch, no scikit-learn, no joblib at inference time.
    """
    from pathlib import Path
    import radius_features as rf
    import hgb_fast as hf
    here = Path(__file__).resolve().parent
    X, _ = rf.radius_features_numpy(lr, sharp, zstd, pitch)
    m1 = _load_radius_model(here / "radius_v1_model.npz")
    m2 = _load_radius_model(here / "radius_v2_model.npz")
    rad = 0.5 * (m1.predict(X) + m2.predict(X))
    rad = np.where(np.isfinite(rad), rad, R0)
    return np.maximum(rad, R0)


_RADIUS_MODELS = {}


def _load_radius_model(path):
    path = str(path)
    got = _RADIUS_MODELS.get(path)
    if got is None:
        import hgb_fast as hf
        got = hf.load_fast(path)
        _RADIUS_MODELS[path] = got
    return got


# --------------------------------------------------------------------------- #
# surface
# --------------------------------------------------------------------------- #
def combine_channels(row_trace, row_retrace):
    trace = np.asarray(row_trace, dtype=np.float64); retrace = np.asarray(row_retrace, dtype=np.float64)
    difference = trace - retrace; offset = np.median(difference); spread = np.median(np.abs(difference - offset))
    return np.minimum(trace, retrace + offset), 1.4826 * spread / np.sqrt(2.0)


def level_image(trace, retrace):
    """Baseline levelling: row offsets by cumulative median row difference, robust quadratic column flattening."""
    rows = [combine_channels(a, b)[0] for a, b in zip(trace, retrace)]
    z = np.array(rows, dtype=np.float64)
    steps = np.median(np.diff(z, axis=0), axis=1); z[1:] -= np.cumsum(steps)[:, None]
    x = np.linspace(-1.0, 1.0, z.shape[1]); column = np.median(z, axis=0); keep = np.ones(x.size, dtype=bool)
    for _ in range(3):
        fit = np.polyfit(x[keep], column[keep], 2); error = column - np.polyval(fit, x)
        spread = 1.4826 * np.median(np.abs(error[keep] - np.median(error[keep]))) + 1e-9
        keep = np.abs(error - np.median(error[keep])) < 3.0 * spread
        if keep.sum() < x.size // 4:
            keep[:] = True; break
    z -= np.polyval(np.polyfit(x[keep], column[keep], 2), x)[None, :]
    return z


def cone_sphere_kernel(radius_nm, pixel_size_nm, depth_nm, half_angle_deg=HALF_ANGLE_DEG):
    angle = np.radians(half_angle_deg)
    tangent = radius_nm * np.cos(angle); cap_depth = radius_nm * (1.0 - np.sin(angle))
    if depth_nm <= cap_depth:
        reach = np.sqrt(depth_nm * (2.0 * radius_nm - depth_nm))
    else:
        reach = tangent + (depth_nm - cap_depth) * np.tan(angle)
    half = int(np.floor(reach / pixel_size_nm))
    axis = np.arange(-half, half + 1) * float(pixel_size_nm)
    r = np.hypot(axis[None, :], axis[:, None])
    cap = radius_nm - np.sqrt(radius_nm ** 2 - np.minimum(r, tangent) ** 2)
    return -(cap + np.maximum(r - tangent, 0.0) / np.tan(angle))


def erode_rows(image, radius_per_line, pixel_size_nm, depth_nm, half_angle_deg=HALF_ANGLE_DEG):
    """Villarrubia erosion with per-source-row tip kernels (grouped by constant radius)."""
    image = np.asarray(image, dtype=np.float64); ny, nx = image.shape
    surface = image.copy(); radii = np.asarray(radius_per_line, dtype=np.float64); start = 0
    while start < ny:
        stop = start + 1
        while stop < ny and radii[stop] == radii[start]:
            stop += 1
        kernel = cone_sphere_kernel(radii[start], pixel_size_nm, depth_nm, half_angle_deg)
        half = kernel.shape[0] // 2
        for i, j in np.argwhere(kernel >= -depth_nm):
            u, v = j - half, i - half
            if u == 0 and v == 0:
                continue
            y_lo, y_hi = max(start, v), min(stop, ny + v); x_lo, x_hi = max(0, u), min(nx, nx + u)
            if y_lo >= y_hi or x_lo >= x_hi:
                continue
            target = surface[y_lo - v:y_hi - v, x_lo - u:x_hi - u]
            np.minimum(target, image[y_lo:y_hi, x_lo:x_hi] - kernel[i, j], out=target)
        start = stop
    return surface


def quantize_radius(tip, ratio=QUANT_RATIO, r0=R0):
    tip = np.maximum(np.asarray(tip, dtype=np.float64), r0)
    return r0 * ratio ** np.round(np.log(tip / r0) / np.log(ratio))


def surface_tip_radius(R7, shape_info, class_probs=None, r0=R0, ratio=QUANT_RATIO,
                       r2_min=SHAPE_R2_MIN, line_radius=None, P_raw_ref=None):
    """Choose the per-row radius used for erosion, then quantize to the ladder.

    Shape-fit radius is used only when the scan is predicted class 1/2 and the
    shape fit is reliable; otherwise the nominal r0 kernel is used.
    If ``line_radius`` is given it is used directly for non-shape cases (kept
    for experiments / backward compatibility).
    """
    use_shape = shape_info["r2"] >= r2_min
    if class_probs is not None:
        pc = 1 + int(np.argmax(np.asarray(class_probs)[1:]))
        use_shape = use_shape and (pc in (1, 2))
    if use_shape:
        tip = R7
    elif line_radius is not None:
        tip = line_radius
    else:
        # time-constant kernel: use the median raw v6 curve (or r0 if absent)
        lvl = r0
        if P_raw_ref is not None:
            lvl = max(float(np.median(P_raw_ref)), r0)
        tip = np.full(len(R7), lvl)
    return quantize_radius(tip, ratio, r0), use_shape


def reconstruct_surface(trace, retrace, R7, shape_info, pitch, class_probs=None,
                        depth_nm=EROSION_DEPTH_NM, alpha=HALF_ANGLE_DEG, ratio=QUANT_RATIO,
                        r2_min=SHAPE_R2_MIN, r0=R0, line_radius=None, P_raw_ref=None):
    image = level_image(trace, retrace)
    tip, use_shape = surface_tip_radius(R7, shape_info, class_probs, r0=r0, ratio=ratio,
                                        r2_min=r2_min, line_radius=line_radius, P_raw_ref=P_raw_ref)
    depth = min(float(depth_nm), float(np.ptp(image)))
    surface = erode_rows(image, tip, float(pitch), depth, alpha) if depth > 0 else image
    return surface, dict(use_shape=bool(use_shape), tip_min=float(tip.min()), tip_max=float(tip.max()))


def reconstruct_scan(trace, retrace, pitch, lr=None, sharp=None, zstd=None,
                     class_probs=None, P_raw=None, depth_nm=EROSION_DEPTH_NM,
                     ratio=QUANT_RATIO, r2_min=SHAPE_R2_MIN, line_radius=None):
    """Full post-scan reconstruction. Supply P_raw or (lr, sharp, zstd) for the v6 curve."""
    if P_raw is None:
        P_raw = raw_radius_curve(lr, sharp, zstd, pitch)
    R7, sh = radius_from_curve(P_raw)
    surface, sinfo = reconstruct_surface(trace, retrace, R7, sh, pitch, class_probs=class_probs,
                                         depth_nm=depth_nm, ratio=ratio, r2_min=r2_min,
                                         line_radius=line_radius, P_raw_ref=P_raw)
    return dict(tip_radius_per_line=R7.astype(np.float32), surface=surface.astype(np.float32),
                shape={k: sh[k] for k in ("yc", "yp", "c", "d", "r2", "plateau")},
                surface_info=sinfo)
