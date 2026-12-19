"""Single-frame reconstructors.  Signature: f(obs, mask) -> filled (H,W) float64.

obs  : (H,W) float64, measured values (anything at missing pixels; it is never read there)
mask : (H,W) bool, True = missing
Every function returns the measured pixels bit-identically (enforced by `finish`).
"""
from __future__ import annotations

import numpy as np


def finish(filled, obs, mask):
    out = np.where(mask, filled, obs)
    assert np.isfinite(out).all()
    return out


def bracket(mask, axis=0):
    """For every pixel: index of the nearest measured pixel before / after it along `axis`
    (-1 / n when there is none)."""
    m = np.moveaxis(mask, axis, 0)
    n = m.shape[0]
    idx = np.arange(n).reshape((n,) + (1,) * (m.ndim - 1))
    up = np.maximum.accumulate(np.where(~m, idx, -1), axis=0)
    dn = np.minimum.accumulate(np.where(~m, idx, n)[::-1], axis=0)[::-1]
    return np.moveaxis(up, 0, axis), np.moveaxis(dn, 0, axis)


def _lerp_axis0(obs, mask):
    """Linear interpolation along axis 0 between the bracketing measured pixels, constant
    extrapolation at the ends (np.interp semantics).  NaN where a column has no measured pixel."""
    H = mask.shape[0]
    up, dn = bracket(mask, 0)
    cols = np.broadcast_to(np.arange(mask.shape[1]), mask.shape)
    has_up, has_dn = up >= 0, dn < H
    vu = np.where(has_up, obs[np.clip(up, 0, H - 1), cols], np.nan)
    vd = np.where(has_dn, obs[np.clip(dn, 0, H - 1), cols], np.nan)
    y = np.arange(H)[:, None]
    span = np.maximum(dn - up, 1)
    t = (y - up) / span
    both = vu + (vd - vu) * t
    out = np.where(has_up & has_dn, both, np.where(has_up, vu, vd))
    return out, up, dn


def linear(obs, mask):
    """FIXED BASELINE: per-column linear interpolation between measured pixels (across scan lines),
    nearest-value extrapolation at the frame edge.  Columns without any measured pixel are filled by
    the same rule along the row; a frame with no usable pixel gets the mean of what was measured."""
    obs = np.where(mask, 0.0, obs)
    out, _, _ = _lerp_axis0(obs, mask)
    bad = np.isnan(out)
    if bad.any():
        row_fill, _, _ = _lerp_axis0(np.where(bad, 0.0, out).T, bad.T)
        out = np.where(bad, row_fill.T, out)
        if np.isnan(out).any():
            out = np.where(np.isnan(out), obs[~mask].mean() if (~mask).any() else 0.0, out)
    return finish(out, obs, mask)


def linear_rows(obs, mask):
    """Linear interpolation along the fast axis (within scan lines)."""
    return finish(linear(np.where(mask, 0.0, obs).T, mask.T).T, obs, mask)


def gap_geometry(mask):
    """Per-pixel distances (in pixels) to the bracketing measured pixels along columns and rows.
    Missing brackets are reported as a large distance (frame size)."""
    H, W = mask.shape
    y, x = np.arange(H)[:, None], np.arange(W)[None, :]
    up, dn = bracket(mask, 0)
    lf, rt = bracket(mask, 1)
    d_up = np.where(up >= 0, y - up, H).astype(np.float64)
    d_dn = np.where(dn < H, dn - y, H).astype(np.float64)
    d_lf = np.where(lf >= 0, x - lf, W).astype(np.float64)
    d_rt = np.where(rt < W, rt - x, W).astype(np.float64)
    return d_up, d_dn, d_lf, d_rt


# ----------------------------------------------------------------------------
# anisotropic two-axis bridge ("bridge2d")
# ----------------------------------------------------------------------------

def _smooth1d(a, k, axis):
    if k <= 1:
        return a
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(a, size=k, axis=axis, mode="nearest")


def _axis_bridge(obs, mask, smooth=9, alpha=1.0, robust=False):
    """1-D bridge along axis 0 for every pixel: mean (linear interpolation), geometric factor
    h = (a*b/(a+b))**alpha (a**alpha with a single anchor; inf with none) and a local increment
    variance s estimated from measured data only.

    Amplitude samples A = |difference of the two bracketing measured pixels| / span**(alpha/2).
    Local scale: mean of A over the neighbours across the gap (axis 1).  Global scale: the 90 %
    quantile of A over all consecutive measured pairs / 1.645 (robust=True; heavy-tailed height maps
    make a mean-square scale useless for interval coverage) or its root mean square (robust=False).
    s = (0.5*local + 0.5*global)**2."""
    H, W = mask.shape
    mean, up, dn = _lerp_axis0(obs, mask)
    y = np.arange(H)[:, None]
    cols = np.broadcast_to(np.arange(W), mask.shape)
    has_up, has_dn = up >= 0, dn < H
    a = np.where(has_up, y - up, 0).astype(np.float64)
    b = np.where(has_dn, dn - y, 0).astype(np.float64)
    both = has_up & has_dn
    h = np.where(both, (a * b / np.maximum(a + b, 1)) ** alpha, np.where(has_up, a ** alpha, np.where(has_dn, b ** alpha, np.inf)))
    vu = obs[np.clip(up, 0, H - 1), cols]
    vd = obs[np.clip(dn, 0, H - 1), cols]
    span = np.maximum(dn - up, 1).astype(np.float64)
    amp = np.where(both, np.abs(vd - vu) / span ** (alpha / 2), np.nan)
    # one sample per consecutive measured pair: adjacent measured pixels, and the first pixel of each gap
    pair = ~mask[1:] & ~mask[:-1]
    first = mask & both & (a == 1)
    samples = np.concatenate([np.abs(obs[1:] - obs[:-1])[pair], amp[first]])
    if samples.size == 0:
        g = float(np.std(obs[~mask])) if (~mask).any() else 1.0
    elif robust:
        g = float(np.quantile(samples, 0.9)) / 1.645
    else:
        g = float(np.sqrt(np.mean(samples ** 2)))
    ok = np.isfinite(amp) & mask
    num = _smooth1d(np.where(ok, amp, 0.0), smooth, 1)
    den = _smooth1d(ok.astype(np.float64), smooth, 1)
    loc = np.where(den > 0, num / np.maximum(den, 1e-12), g)
    s = (0.5 * loc + 0.5 * g) ** 2
    return mean, h, s


def bridge2d(obs, mask, smooth=9, alpha_w=2.0, alpha=1.0, robust=False, return_parts=False):
    """Inverse-variance fusion of the column-wise and row-wise linear interpolants.

    Each axis is modelled as a locally scaled bridge between its two bracketing measured pixels;
    the axis with the shorter / smoother gap dominates.  Fully missing rows therefore reduce to the
    column-wise fixed baseline, and pixel runs inside a scan line to the row-wise interpolant.
    alpha_w is the gap-length exponent of the fusion weights, alpha that of the reported std.
    Returns (recon, raw_std); raw_std is uncalibrated (see fillgaps.uncertainty)."""
    obs = np.where(mask, 0.0, obs)

    def axes(al):
        mc, hc, sc = _axis_bridge(obs, mask, smooth, al, robust)
        mr, hr, sr = _axis_bridge(obs.T, mask.T, smooth, al, robust)
        mr, hr, sr = mr.T, hr.T, sr.T
        vc = np.where(np.isfinite(hc) & np.isfinite(mc), hc * sc, np.inf)
        vr = np.where(np.isfinite(hr) & np.isfinite(mr), hr * sr, np.inf)
        return mc, mr, 1.0 / np.maximum(vc, 1e-9), 1.0 / np.maximum(vr, 1e-9)

    mc, mr, wc, wr = axes(alpha_w)
    wsum = wc + wr
    none = wsum <= 0
    fallback = obs[~mask].mean() if (~mask).any() else 0.0
    mean = (np.where(wc > 0, wc * np.nan_to_num(mc), 0.0) + np.where(wr > 0, wr * np.nan_to_num(mr), 0.0)) / np.where(none, 1.0, wsum)
    mean = np.where(none, fallback, mean)
    if alpha != alpha_w:
        _, _, wc, wr = axes(alpha)
        wsum = wc + wr
    var = np.where(wsum <= 0, np.var(obs[~mask]) if (~mask).any() else 1.0, 1.0 / np.where(wsum <= 0, 1.0, wsum))
    std = np.sqrt(np.where(mask, var, 0.0))
    out = finish(mean, obs, mask)
    if return_parts:
        return out, std, dict(mc=mc, mr=mr)
    return out, std


def col_bridge_std(obs, mask):
    """Raw std of the fixed baseline: column-wise bridge between the bracketing measured pixels."""
    obs = np.where(mask, 0.0, obs)
    mean, h, s = _axis_bridge(obs, mask, 9, 1.0, False)
    spread = float(np.std(obs[~mask])) if (~mask).any() else 1.0
    return np.where(mask, np.where(np.isfinite(h), np.sqrt(np.where(np.isfinite(h), h, 0.0) * s), spread), 0.0)


# ----------------------------------------------------------------------------
# structured: bridge2d + edge-following fill of fully missing rows
# ----------------------------------------------------------------------------

def structured(obs, mask, cubic=0.5, **warp_kw):
    """bridge2d everywhere; runs of fully missing rows between two fully measured rows are filled
    by edge-following interpolation (fillgaps.warp) plus `cubic` times the smoothed monotone-cubic
    correction.  Returns (recon, raw_std); the raw std is the bridge2d one."""
    from . import warp
    base, std = bridge2d(obs, mask)
    o = np.where(mask, 0.0, obs)
    w, done = warp.warp_rows(o, mask, **warp_kw)
    if not done.any():
        return base, std
    out = np.where(done, w, base)
    if cubic:
        out = out + cubic * np.where(done, warp.cubic_correction(o, mask), 0.0)
    return finish(out, o, mask), std
