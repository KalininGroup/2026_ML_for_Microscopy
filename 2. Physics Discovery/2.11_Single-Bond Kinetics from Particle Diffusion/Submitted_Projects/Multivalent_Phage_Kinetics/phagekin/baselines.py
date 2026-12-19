"""Transparent bond-state baselines (Stage 3).

All baselines share a label-free, per-movie estimate of the mobility ladder D_k = A/(k + delta):
  D_1 from the first three steps of every track (k = 1 for ~90 % of them), divided by a calibration
  factor (0.947 by default; refit on training movies in leave-one-movie-out validation), and
  A = D_1 (1 + delta).
  sigma^2 from the short-lag ensemble MSD intercept is NOT used (Stage 2 showed it is biased by state
  switching); baselines assume sigma^2 = sig2 (default 1e-3 um^2, the Stage-1 CVE scale).

1. threshold      one-step maximum likelihood: k_t = argmax_k  log N2(dx_t, dy_t | v_k(dt_t))
2. rolling        centred rolling mean of dr2/(4 dt) over w steps -> nearest state in log D
3. rolling+median rolling result smoothed by a running median of width m (per track)
(4. the standard HMM lives in hmm.fit_std)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from .hmm import MovieData


def first_step_D1(md: MovieData, n_steps=3, calib=0.947):
    i = np.arange(len(md.df)) - np.repeat(md.starts, md.lengths)
    ok = (i >= 1) & (i <= n_steps) & (md.dfi == 0)
    return float(md.dr2[ok].mean() / (4 * md.dt) / calib)


def ladder(md, N, delta=0.24, calib=0.947):
    D1 = first_step_D1(md, calib=calib)
    A = D1 * (1 + delta)
    return A / (np.arange(1, N + 1) + delta), A


def _per_track_fill(md, step_vals):
    """Copy step-level values (defined at rows that end a step) to the first row of each track."""
    v = step_vals.copy()
    for s, L in zip(md.starts, md.lengths):
        v[s] = v[s + 1] if L > 1 else v[s]
    return v


def threshold(md: MovieData, D, sig2=1e-3):
    dt = (md.dfi + 1) * md.dt
    V = 2 * D[None, :] * dt[:, None] + 2 * sig2
    ll = -np.log(V) - md.dr2[:, None] / (2 * V)
    k = ll.argmax(1) + 1
    k = _per_track_fill(md, k)
    k[md.starts[md.lengths == 1]] = 1
    return k


def rolling(md: MovieData, D, w=11, sig2=1e-3, median=0):
    dt = (md.dfi + 1) * md.dt
    y = md.dr2 / (4 * dt) - sig2 / dt                        # per-step D estimate (noise-corrected)
    out = np.ones(len(y), int)
    logD = np.log(D)
    for s, L in zip(md.starts, md.lengths):
        if L < 2:
            continue
        v = y[s + 1:s + L]
        n = len(v); h = w // 2
        cs = np.r_[0.0, np.cumsum(v)]
        lo = np.clip(np.arange(n) - h, 0, n); hi = np.clip(np.arange(n) + h + 1, 0, n)
        c = (cs[hi] - cs[lo]) / (hi - lo)              # centred window mean, truncated at track ends
        c = np.maximum(c, 1e-6)
        k = np.abs(np.log(c)[:, None] - logD[None, :]).argmin(1) + 1
        if median > 1:
            k = median_filter(k, size=median, mode="nearest")
        out[s + 1:s + L] = k
        out[s] = k[0]
    return out
