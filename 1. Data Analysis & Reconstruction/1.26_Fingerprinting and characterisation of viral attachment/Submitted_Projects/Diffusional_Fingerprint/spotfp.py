"""
Coordinate-level fingerprints, computed from the localisations and independent of DC-MSS.

Motivation: the DC-MSS state labels inherit a per-well mobility scale (wells differ by
an order of magnitude in the diffusion coefficient of their "immobile" segments, which
sits at the localisation-error floor), so the state occupancies are not safe to compare
across wells on their own. The descriptors here are computed directly from x, y and the
frame numbers, include an explicit localisation-noise term, and contain scale-free
quantities (anomalous exponent, straightness, turning-angle correlation, non-Gaussian
parameter) that do not move when the whole mobility scale does.

Every track is cut to its first `window` localisations, the same window used by
`sarsfp.truncate_runs`, so coordinate and DC-MSS fingerprints refer to the same points.

Gaps matter: 71 % of tracks have at least one missing frame (TrackMate gap closing), so
all lags are computed on true frame differences, never on row distance.

    import spotfp
    fp = spotfp.compute_all(spotfp.DRIVE, window=40)      # ~1 min over all 275 movies
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

DRIVE = Path(os.environ.get(
    "SARS2_ROOT",
    "/media/hache/Elements/hackathon_work/SARS2_surface_dynamics_hackathon"))
MAX_LAG = 10
FIT_LAGS = 5          # lags used for the MSD fits


def _track_arrays(sp: pd.DataFrame, window: int, max_span_factor=3):
    """Dense (n_tracks, span) arrays of x and y, indexed by frame offset. NaN where the
    frame holds no localisation."""
    sp = sp.sort_values(["track_id", "frame"])
    first = sp.groupby("track_id", sort=False).head(window)
    g = first.groupby("track_id", sort=False)
    n_pts = g.size()
    keep = n_pts[n_pts == window].index
    if len(keep) == 0:
        return None
    first = first[first["track_id"].isin(keep)]
    g = first.groupby("track_id", sort=False)
    off = (first["frame"] - g["frame"].transform("min")).to_numpy()
    span = int(min(off.max() + 1, window * max_span_factor))
    ok = off < span
    codes, tracks = pd.factorize(first["track_id"], sort=False)
    n = len(tracks)
    X = np.full((n, span), np.nan)
    Y = np.full((n, span), np.nan)
    X[codes[ok], off[ok]] = first["x"].to_numpy()[ok]
    Y[codes[ok], off[ok]] = first["y"].to_numpy()[ok]
    return tracks, X, Y


def _msd(X, Y, max_lag):
    """Time-averaged MSD per track for lags 1..max_lag, over true frame differences."""
    n, span = X.shape
    L = min(max_lag, span - 1)
    msd = np.full((n, max_lag), np.nan)
    cnt = np.zeros((n, max_lag))
    for k in range(1, L + 1):
        dx = X[:, k:] - X[:, :-k]
        dy = Y[:, k:] - Y[:, :-k]
        d2 = dx * dx + dy * dy
        with np.errstate(invalid="ignore"):
            msd[:, k - 1] = np.nanmean(d2, axis=1)
        cnt[:, k - 1] = np.sum(~np.isnan(d2), axis=1)
    msd[cnt < 3] = np.nan            # too few pairs to average
    return msd, cnt


def _fit_alpha(msd):
    """Anomalous exponent: slope of log MSD vs log lag over the first FIT_LAGS lags."""
    k = np.arange(1, FIT_LAGS + 1, dtype=float)
    lk = np.log(k)
    m = msd[:, :FIT_LAGS]
    with np.errstate(divide="ignore", invalid="ignore"):
        lm = np.log(m)
    good = np.isfinite(lm)
    nvalid = good.sum(axis=1)
    lmz = np.where(good, lm, 0.0)
    lkz = np.where(good, lk, 0.0)
    n = np.maximum(nvalid, 1)
    sx, sy = lkz.sum(1), lmz.sum(1)
    sxx = (lkz * lkz).sum(1)
    sxy = (lkz * lmz).sum(1)
    den = n * sxx - sx * sx
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = (n * sxy - sx * sy) / den
    alpha[(nvalid < 3) | (den == 0)] = np.nan
    return alpha


def _fit_linear_msd(msd, dt):
    """MSD(k) = 4 D dt k + 4 sigma^2 over the first FIT_LAGS lags.
    Returns D (um^2/s) and the localisation noise sigma (um); sigma^2 may come out
    negative for confined motion, in which case sigma is NaN."""
    k = np.arange(1, FIT_LAGS + 1, dtype=float)
    m = msd[:, :FIT_LAGS]
    good = np.isfinite(m)
    nvalid = good.sum(axis=1)
    mz = np.where(good, m, 0.0)
    kz = np.where(good, k, 0.0)
    n = np.maximum(nvalid, 1)
    sx, sy = kz.sum(1), mz.sum(1)
    sxx = (kz * kz).sum(1)
    sxy = (kz * mz).sum(1)
    den = n * sxx - sx * sx
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = (n * sxy - sx * sy) / den
        inter = (sy - slope * sx) / n
    bad = (nvalid < 3) | (den == 0)
    slope[bad] = np.nan
    inter[bad] = np.nan
    D = slope / (4.0 * dt)
    with np.errstate(invalid="ignore"):
        sigma = np.sqrt(np.where(inter > 0, inter, np.nan) / 4.0)
    return D, sigma


def _shape_and_steps(X, Y):
    """Radius of gyration, asphericity, straightness, turning-angle correlation and the
    non-Gaussian parameter of the lag-1 steps."""
    n = X.shape[0]
    mx = np.nanmean(X, axis=1, keepdims=True)
    my = np.nanmean(Y, axis=1, keepdims=True)
    cx, cy = X - mx, Y - my
    with np.errstate(invalid="ignore"):
        sxx = np.nanmean(cx * cx, axis=1)
        syy = np.nanmean(cy * cy, axis=1)
        sxy = np.nanmean(cx * cy, axis=1)
    tr = sxx + syy
    det = sxx * syy - sxy * sxy
    disc = np.sqrt(np.maximum(tr * tr / 4.0 - det, 0.0))
    l1, l2 = tr / 2.0 + disc, tr / 2.0 - disc
    Rg = np.sqrt(np.maximum(tr, 0.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        asph = (l1 - l2) / (l1 + l2)

    dx = X[:, 1:] - X[:, :-1]
    dy = Y[:, 1:] - Y[:, :-1]
    step2 = dx * dx + dy * dy
    with np.errstate(invalid="ignore"):
        m2 = np.nanmean(step2, axis=1)
        m4 = np.nanmean(step2 * step2, axis=1)
        path = np.nansum(np.sqrt(step2), axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        ngp = m4 / (2.0 * m2 * m2) - 1.0          # 0 for Gaussian steps

    idx = np.arange(X.shape[1])
    fi = np.array([idx[np.isfinite(r)][0] if np.isfinite(r).any() else 0 for r in X])
    li = np.array([idx[np.isfinite(r)][-1] if np.isfinite(r).any() else 0 for r in X])
    rows = np.arange(n)
    net = np.hypot(X[rows, li] - X[rows, fi], Y[rows, li] - Y[rows, fi])
    with np.errstate(invalid="ignore", divide="ignore"):
        straight = net / path

    # turning angles between consecutive complete steps
    ux, uy = dx[:, :-1], dy[:, :-1]
    vx, vy = dx[:, 1:], dy[:, 1:]
    nu = np.hypot(ux, uy)
    nv = np.hypot(vx, vy)
    with np.errstate(invalid="ignore", divide="ignore"):
        cosang = (ux * vx + uy * vy) / (nu * nv)
        meancos = np.nanmean(np.where(np.isfinite(cosang), cosang, np.nan), axis=1)
    return Rg, asph, straight, meancos, ngp, m2, np.sqrt(np.maximum(l2, 0))


def compute_movie(path, dt, window=40, max_lag=MAX_LAG) -> pd.DataFrame | None:
    sp = pd.read_parquet(path, columns=["track_id", "frame", "x", "y"])
    arr = _track_arrays(sp, window)
    if arr is None:
        return None
    tracks, X, Y = arr
    msd, cnt = _msd(X, Y, max_lag)
    alpha = _fit_alpha(msd)
    D_fit, sigma = _fit_linear_msd(msd, dt)
    Rg, asph, straight, meancos, ngp, m2, lmin = _shape_and_steps(X, Y)
    with np.errstate(invalid="ignore", divide="ignore"):
        msd_ratio = msd[:, min(7, max_lag - 1)] / msd[:, 0]
    out = pd.DataFrame({
        "track_id": tracks,
        "msd1_um2": msd[:, 0],
        "msd2_um2": msd[:, 1] if max_lag > 1 else np.nan,
        "msd8_um2": msd[:, min(7, max_lag - 1)],
        "msd_ratio_8_1": msd_ratio,
        "alpha": alpha,
        "D_fit_um2s": D_fit,
        "sigma_loc_um": sigma,
        "D_app_um2s": msd[:, 0] / (4.0 * dt),
        "Rg_um": Rg,
        "Rmin_um": lmin,
        "asphericity": asph,
        "straightness": straight,
        "turn_meancos": meancos,
        "nongauss": ngp,
        "step2_mean_um2": m2,
        "n_pairs_lag1": cnt[:, 0],
        "frame_interval_s": dt,
        "window_points": window,
    })
    return out


def compute_all(root=DRIVE, window=40, verbose=True) -> pd.DataFrame:
    root = Path(root)
    movies = pd.read_csv(root / "metadata" / "movies.csv")
    wells = pd.read_csv(root / "metadata" / "wells.csv").set_index("well_id")["folder"]
    movies = movies[movies["qc_pass"]]
    out = []
    for i, m in enumerate(movies.itertuples(), 1):
        f = root / "wells" / wells[m.well_id] / "spots" / f"{m.movie_id}.parquet"
        r = compute_movie(f, float(m.frame_interval_s), window=window)
        if r is not None:
            out.append(r)
        if verbose and i % 50 == 0:
            print(f"  {i}/{len(movies)} movies", flush=True)
    return pd.concat(out, ignore_index=True)
