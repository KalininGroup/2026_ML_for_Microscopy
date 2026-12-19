"""Bond fluctuation spectroscopy (FCS-style analysis of mobility; idea and first test by the team lead,
original script copied to src/fcs_lead_test.py).

Squared steps s_t = dx^2 + dy^2 carry the bond number through D_n. For independent binding sites
(linear birth-death) the bond number relaxes at lambda = kon c + koff + kdig, independent of N, so
the autocorrelation of s over lag tau (pooled over tracks, gaps masked) decays as
A exp(-lambda tau) + B. No single event is detected.

Occupancy p = kon c / lambda comes from the mean bond number of attached particles,
<n> = N p / (1 - (1-p)^N)  (binomial conditioned on n >= 1).  Then kon c = lambda p, koff+kdig = lambda (1-p).
The raw lambda is biased (1/(n+beta) nonlinearity, landing transients, per-particle scatter); the
factor is calibrated on simulations (src/fcs_calibrate.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq, curve_fit

LMAX = 300
LO = 3
MIN_SPAN = 100  # frames


def track_arrays(df, frame_range=None):
    """Per-track squared-step arrays on the frame grid (NaN where a frame or its predecessor is
    missing). frame_range=(f0, f1): keep only steps whose frame lies in that window."""
    df = df.sort_values(["track_id", "frame"])
    out = []
    for _, g in df.groupby("track_id", sort=False):
        fr = g.frame.to_numpy()
        if fr[-1] - fr[0] < MIN_SPAN:
            continue
        n = fr[-1] - fr[0] + 1
        X = np.full(n, np.nan)
        Y = np.full(n, np.nan)
        X[fr - fr[0]] = g.x_um.to_numpy()
        Y[fr - fr[0]] = g.y_um.to_numpy()
        s = np.full(n, np.nan)
        s[1:] = (X[1:] - X[:-1]) ** 2 + (Y[1:] - Y[:-1]) ** 2
        if frame_range is not None:
            f = fr[0] + np.arange(n)
            s[(f < frame_range[0]) | (f >= frame_range[1])] = np.nan
            if np.isfinite(s).sum() < MIN_SPAN:
                continue
        out.append(s)
    return out


def acf(arrs, L=LMAX):
    """Normalised autocorrelation of the pooled, mean-subtracted series (gap-masked, via FFT)."""
    mu = np.nanmean(np.concatenate(arrs))
    num = np.zeros(L + 1)
    cnt = np.zeros(L + 1)
    for x in arrs:
        m = np.isfinite(x)
        y = np.where(m, x - mu, 0.0)
        n = len(y)
        nf = 1 << int(np.ceil(np.log2(2 * n)))
        fy = np.fft.rfft(y, nf)
        fm = np.fft.rfft(m.astype(float), nf)
        k = min(L, n - 1) + 1
        num[:k] += np.fft.irfft(fy * np.conj(fy), nf)[:k]
        cnt[:k] += np.round(np.fft.irfft(fm * np.conj(fm), nf)[:k])
    c = num / np.maximum(cnt, 1)
    return c / c[0]


def _f(t, A, lam, B):
    return A * np.exp(-lam * t) + B


def fit_lambda(c, dt=1.0, lo=LO, hi=LMAX):
    """lambda in 1/s (lags lo..hi frames)."""
    t = np.arange(lo, hi + 1)
    p, cov = curve_fit(_f, t, c[lo:hi + 1], p0=(c[lo], 0.03, 0.0), maxfev=20000)
    return p[1] / dt, np.sqrt(cov[1, 1]) / dt, p


def occupancy(mean_n, N):
    """Solve <n | n>=1> = N p / (1 - (1-p)^N) for p."""
    if mean_n <= 1.0 + 1e-9:
        return 1e-6
    if mean_n >= N:
        return 1 - 1e-6
    return brentq(lambda p: N * p / (1 - (1 - p) ** N) - mean_n, 1e-9, 1 - 1e-12)


def movie_lambda(df, dt=1.0, windows=None, n_frames=None):
    """Whole-movie lambda and, optionally, lambda in `windows` equal time windows."""
    c = acf(track_arrays(df))
    lam, err, p = fit_lambda(c, dt)
    out = dict(lam_raw=lam, lam_raw_err=err, acf_A=p[0], acf_B=p[2])
    if windows:
        edges = np.linspace(0, n_frames, windows + 1)
        for k in range(windows):
            try:
                cw = acf(track_arrays(df, (edges[k], edges[k + 1])))
                out[f"lam_raw_w{k}"] = fit_lambda(cw, dt)[0]
            except (RuntimeError, ValueError):
                out[f"lam_raw_w{k}"] = np.nan
    return out, c
