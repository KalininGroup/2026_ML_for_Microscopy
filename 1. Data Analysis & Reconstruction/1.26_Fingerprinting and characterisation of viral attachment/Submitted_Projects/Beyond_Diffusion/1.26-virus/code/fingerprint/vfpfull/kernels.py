"""Verified numerical kernels, copied unchanged from the screening and
reliability implementations.

Every function in this module is a verbatim copy (modulo module-level constant
imports) of the implementation whose outputs were reproduced check-for-check in
stage 1 of the pilot review.  Nothing here is re-derived.  The focused
extractor in :mod:`vfpfull.extract` calls these and is verified against the
saved pilot features before use.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import (LAG_REL_TOL, MAX_MSD_LAG_S, MIN_FIT_LAGS, MIN_MOMENT_PAIRS,
                     MIN_PAIRS, REFERENCE_LAGS_S, STATE_COL, STATES)


# --------------------------------------------------------------- primitives
def num(x):
    try:
        return float(x) if pd.notna(x) else np.nan
    except (ValueError, TypeError):
        return np.nan


def divide(a, b):
    return a / b if np.isfinite(a) and np.isfinite(b) and b != 0 else np.nan


def finite(v):
    a = pd.to_numeric(pd.Series(v), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return a[np.isfinite(a)]


def entropy(p):
    p = finite(p)
    p = p[p > 0]
    return -np.sum(p * np.log(p)) if len(p) else np.nan


def weighted_mean(v, w):
    v, w = (pd.to_numeric(pd.Series(a), errors="coerce").to_numpy(dtype=float, na_value=np.nan)
            for a in (v, w))
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)
    return np.average(v[ok], weights=w[ok]) if ok.any() else np.nan


def lag_vectors(fr, xy, k):
    """Displacement vectors whose endpoints are exactly ``k`` frames apart.

    Gaps may be spanned (both endpoints observed); coordinates are never
    interpolated.
    """
    j = np.searchsorted(fr, fr + k)
    i = np.flatnonzero(j < len(fr))
    j = j[i]
    hit = fr[j] == fr[i] + k
    return xy[j[hit]] - xy[i[hit]]


def apparent_d(fr, xy, dt):
    v = lag_vectors(fr, xy, 1)
    r2 = np.sum(v * v, axis=1)
    return (np.mean(r2) / (4 * dt) if len(r2) >= MIN_PAIRS else np.nan), len(r2)


def exact_lag_interpolated_msd(fr, xy, dt, t):
    """MSD at a fixed *physical* lag, linearly interpolated in MSD-vs-lag.

    Only between two supported observed frame lags; never extrapolated and
    never by interpolating coordinates.
    """
    z = t / dt
    lo, hi = int(np.floor(z + 1e-10)), int(np.ceil(z - 1e-10))
    if lo < 1:
        return np.nan                      # no invented MSD at lag zero
    values = []
    for k in sorted(set([lo, hi])):
        v = lag_vectors(fr, xy, k)
        if len(v) < MIN_PAIRS:
            return np.nan
        values.append((k * dt, np.mean(np.sum(v * v, axis=1))))
    if len(values) == 1:
        return values[0][1]
    return np.interp(t, [v[0] for v in values], [v[1] for v in values])


def five_lag_D(fr, xy, ignore_gaps=False, min_pairs=MIN_PAIRS):
    """DC-MSS-style fixed five-lag slope, in coordinate units**2 per frame."""
    vals = []
    for k in range(1, 6):
        v = xy[k:] - xy[:-k] if ignore_gaps else lag_vectors(fr, xy, k)
        if len(v) < min_pairs:
            return np.nan
        y = np.mean(np.sum(v * v, axis=1))
        if not np.isfinite(y) or y <= 0:
            return np.nan
        vals.append(np.log(y / k))
    return np.exp(np.mean(vals)) / 4


def normalized_change(early, late):
    return (late - early) / (late + early) if np.isfinite(early) and np.isfinite(late) and early + late > 0 else np.nan


# ------------------------------------------------------------- validation
def validate_inputs(tr, sp, sg):
    """Exact copy of the screening validator (structural invariants)."""
    sp = sp.sort_values("frame").reset_index(drop=True)
    sg = sg.sort_values("seg_idx").reset_index(drop=True)
    fr = sp.frame.to_numpy(dtype=int)
    xy = sp[["x", "y"]].to_numpy(float)
    dt = float(tr["frame_interval_s"])
    if len(fr) != int(tr["n_spots"]) or len(fr) < 2 or np.any(np.diff(fr) <= 0):
        raise ValueError("Spot count/frame problem")
    if not np.isfinite(xy).all() or not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid coordinates/dt")
    if not np.allclose(sp.time_s.to_numpy(float) - sp.time_s.iloc[0],
                       (fr - fr[0]) * dt, atol=1e-5, rtol=1e-5):
        raise ValueError("Time/frame mismatch")
    if len(sg) == 0 or not sg[STATE_COL].isin(STATES).all():
        raise ValueError("Missing or unexpected segment state")
    if sg.start_idx.iloc[0] != 1 or sg.end_idx.iloc[-1] != len(fr):
        raise ValueError("Incomplete segment coverage")
    if np.any(sg.start_idx.to_numpy()[1:] != sg.end_idx.to_numpy()[:-1]):
        raise ValueError("Segment boundaries do not share a point")
    return sp, sg, fr, xy, dt


# ------------------------------------------------------- MSD table and fits
def msd_table(fr, xy, dt, T):
    """Actual frame-lag MSD table, as built by ``physical_features``."""
    maxk = int(np.floor(min(MAX_MSD_LAG_S, T / 4) / dt + 1e-9))
    refk = [max(1, round(t / dt)) for t in REFERENCE_LAGS_S]
    ks = sorted(set(range(1, maxk + 1)) | set(refk))
    records = []
    for k in ks:
        r = np.linalg.norm(lag_vectors(fr, xy, k), axis=1)
        records.append((k, k * dt, len(r), np.mean(r * r) if len(r) else np.nan))
    msd = pd.DataFrame(records, columns=["lag_frames", "lag_s", "n_pairs", "msd_um2"])
    return msd, maxk, refk


def alpha_fit(msd, maxk):
    """``alpha`` and the log-fit R-squared, exactly as in ``physical_features``."""
    fit = msd[(msd.lag_frames <= maxk) & (msd.n_pairs >= MIN_PAIRS) & (msd.msd_um2 > 0)]
    out = {"alpha": np.nan, "msd_logfit_r2": np.nan, "n_fit_lags": len(fit),
           "fit_max_lag_s": fit.lag_s.max() if len(fit) else np.nan}
    if len(fit) >= MIN_FIT_LAGS:
        x = fit.lag_s.to_numpy()
        y = fit.msd_um2.to_numpy()
        lx, ly = np.log(x), np.log(y)
        alpha, logc = np.polyfit(lx, ly, 1)
        out["alpha"] = alpha
        out["msd_logfit_r2"] = 1 - divide(np.sum((ly - alpha * lx - logc) ** 2),
                                          np.sum((ly - ly.mean()) ** 2))
    return out, fit


def alpha_nonnegative_fit(msd, alpha, duration_s):
    """Constrained non-negative-exponent refit (``coordinate_additions``)."""
    fit = msd[(msd.lag_s <= min(MAX_MSD_LAG_S, duration_s / 4) + 1e-10)
              & (msd.n_pairs >= MIN_PAIRS) & (msd.msd_um2 > 0)]
    if len(fit) >= MIN_FIT_LAGS and np.isfinite(alpha):
        return max(0.0, alpha)
    return np.nan
