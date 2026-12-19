"""Kalman filter + RTS smoother along the slow-scan (row) axis, one independent filter per column,
vectorised over columns (m-S1-03 idea, arXiv:2609.10638). Constant-velocity state [h, dh/drow].
Process noise q is chosen per image by marginal likelihood of the measured pixels only.
Returns smoothed fill, posterior std, and the causal one-step-ahead prediction std (next-line score)."""
import numpy as np


def _kf(y, obs, q, r):
    """y: (H,W) values (anything at unobserved), obs: (H,W) bool. Returns filtered/predicted moments + loglik."""
    H, W = y.shape
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    Q = q * np.array([[1 / 3, 1 / 2], [1 / 2, 1.0]])
    first = np.argmax(obs, axis=0)
    x = np.zeros((W, 2)); x[:, 0] = y[first, np.arange(W)]
    P = np.zeros((W, 2, 2))
    P[:, 0, 0] = np.var(y[obs]) + 1e-9; P[:, 1, 1] = np.var(y[obs]) / 10 + 1e-9
    xp_all = np.zeros((H, W, 2)); Pp_all = np.zeros((H, W, 2, 2))
    xf_all = np.zeros((H, W, 2)); Pf_all = np.zeros((H, W, 2, 2))
    ll = 0.0
    for t in range(H):
        if t > 0:
            x = x @ F.T
            P = F @ P @ F.T + Q
        xp_all[t], Pp_all[t] = x, P
        o = obs[t]
        if o.any():
            S = P[o, 0, 0] + r
            v = y[t, o] - x[o, 0]
            K = P[o, :, 0] / S[:, None]
            ll += -0.5 * np.sum(np.log(2 * np.pi * S) + v ** 2 / S)
            x = x.copy(); P = P.copy()
            x[o] = x[o] + K * v[:, None]
            P[o] = P[o] - K[:, :, None] * P[o, 0, :][:, None, :]
        xf_all[t], Pf_all[t] = x, P
    return xp_all, Pp_all, xf_all, Pf_all, ll


def rts(y, obs, q, r):
    F = np.array([[1.0, 1.0], [0.0, 1.0]])
    xp, Pp, xf, Pf, ll = _kf(y, obs, q, r)
    H = y.shape[0]
    xs, Ps = xf.copy(), Pf.copy()
    for t in range(H - 2, -1, -1):
        Pinv = np.linalg.inv(Pp[t + 1] + 1e-12 * np.eye(2))
        C = Pf[t] @ F.T @ Pinv                                 # (W,2,2)
        xs[t] = xf[t] + np.einsum('wij,wj->wi', C, xs[t + 1] - xp[t + 1])
        Ps[t] = Pf[t] + C @ (Ps[t + 1] - Pp[t + 1]) @ np.transpose(C, (0, 2, 1))
    return xs[..., 0], np.sqrt(np.maximum(Ps[..., 0, 0], 0)), np.sqrt(np.maximum(Pp[..., 0, 0] + r, 0)), ll


def kalman_fill(x, miss, qgrid=None, r_rel=1e-4):
    """x: 2D, miss: bool. Scale-free: q and r are relative to the variance of measured row-to-row steps."""
    obs = ~miss
    y = np.where(miss, 0.0, x).astype(np.float64)
    d = np.diff(np.where(obs, y, np.nan), axis=0)
    s2 = np.nanvar(d) if np.isfinite(np.nanvar(d)) else np.var(y[obs])
    s2 = max(s2, 1e-12)
    r = r_rel * s2
    qgrid = qgrid if qgrid is not None else [0.03, 0.1, 0.3, 1.0, 3.0]
    best = None
    for qr in qgrid:
        out = rts(y, obs, qr * s2, r)
        if best is None or out[3] > best[3]:
            best = out + (qr,)
    mean, sd, pred_sd, ll, qr = best
    return np.where(miss, mean, x), np.where(miss, sd, 0.0), pred_sd, qr


def bridge_fill(x, miss, smooth=7, local=(15, 5)):
    """Random-walk (Brownian) prior along rows: the RTS mean is exactly per-column linear interpolation,
    the posterior std is the Brownian-bridge std sqrt(q * d1 * d2 / (d1 + d2)), d1/d2 = row distance to
    the measured rows above/below. q per column = mean squared step between measured adjacent rows,
    smoothed across columns. Same accuracy as the baseline, plus a gap- and texture-aware uncertainty."""
    from scipy.ndimage import uniform_filter1d
    from common import linear_fill
    H, W = x.shape
    obs = ~miss
    rec = linear_fill(np.where(miss, 0, x), miss)
    y = np.where(obs, x, np.nan)
    d = np.diff(y, axis=0) ** 2                                  # only measured-measured adjacent pairs
    if local:                                                    # local q: NaN-aware box mean of steps
        from scipy.ndimage import uniform_filter
        dd = np.vstack([d, d[-1:]]); ok = np.isfinite(dd)
        num = uniform_filter(np.where(ok, dd, 0.0), local, mode='nearest')
        den = uniform_filter(ok.astype(float), local, mode='nearest')
        q = np.where(den > 1e-3, num / np.maximum(den, 1e-3), np.nanmean(d))
    else:
        q = np.nanmean(d, axis=0)
        q = np.where(np.isfinite(q), q, np.nanmean(q))
        q = uniform_filter1d(q, smooth, mode='nearest')[None, :]
    rows = np.arange(H)[:, None].repeat(W, 1).astype(float)
    up = np.where(obs, rows, -np.inf); up = np.maximum.accumulate(up, axis=0)
    dn = np.where(obs, rows, np.inf); dn = np.minimum.accumulate(dn[::-1], axis=0)[::-1]
    d1, d2 = rows - up, dn - rows
    with np.errstate(invalid='ignore'):
        var = np.where(np.isfinite(d1) & np.isfinite(d2), d1 * d2 / np.maximum(d1 + d2, 1),
                       np.where(np.isfinite(d1), d1, d2))
    return rec, np.where(miss, np.sqrt(np.maximum(q, 0) * var), 0.0)
