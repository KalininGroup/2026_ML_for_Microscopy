# -*- coding: utf-8 -*-
"""Causal per-line features from a scan's line-feature series (lr / sharp / trdiff / zstd).

Works on both synthetic scans (synth/feat/syn_*.npz) and real cached scans
(cache/{split}_{sid}.npz). Every feature at line y uses only lines 0..y.
"""
import numpy as np
import pandas as pd

EPS = 1e-6


def _roll(x, w, how, min_periods=None):
    s = pd.Series(x, dtype="float64")
    r = s.rolling(w, min_periods=min_periods if min_periods is not None else max(3, w // 8))
    if how == "q25":
        return r.quantile(0.25).to_numpy()
    if how == "q50":
        return r.quantile(0.50).to_numpy()
    if how == "q75":
        return r.quantile(0.75).to_numpy()
    if how == "q90":
        return r.quantile(0.90).to_numpy()
    if how == "max":
        return r.max().to_numpy()
    if how == "mean":
        return r.mean().to_numpy()
    raise ValueError(how)


def _finite_frac(x, w):
    return pd.Series(np.isfinite(x).astype(float)).rolling(w, min_periods=1).mean().to_numpy()


def build_features(lr, sharp, trdiff, zstd, pitch, n=None):
    """Return (X [n, F] float32, names). Line y row uses lines <= y only."""
    lr = np.asarray(lr, dtype="float64")
    n = len(lr) if n is None else int(n)
    sharp = np.log(np.maximum(np.asarray(sharp, float), EPS))
    trdiff = np.log(np.maximum(np.asarray(trdiff, float), EPS))
    zstd = np.log(np.maximum(np.asarray(zstd, float), EPS))
    out = {}

    # ---- baseline from first 100 lines (clean before first possible onset 103)
    B = slice(0, min(100, n))
    fin = np.isfinite(lr[B])
    if fin.sum() >= 5:
        b_med = float(np.median(lr[B][fin]))
        b_q25 = float(np.quantile(lr[B][fin], 0.25))
        b_q75 = float(np.quantile(lr[B][fin], 0.75))
        b_q90 = float(np.quantile(lr[B][fin], 0.90))
        b_mad = float(np.median(np.abs(lr[B][fin] - b_med))) + 0.05
        b_fin = float(fin.mean())
    else:
        b_med = b_q25 = b_q75 = b_q90 = np.nan
        b_mad = 0.2
        b_fin = float(fin.mean()) if len(fin) else 0.0
    out["b_med"] = np.full(n, b_med)
    out["b_q25"] = np.full(n, b_q25)
    out["b_mad"] = np.full(n, b_mad)
    out["b_fin"] = np.full(n, b_fin)
    out["pitch"] = np.full(n, float(pitch))

    # ---- lr rolling stats and their deltas vs baseline
    for w in (8, 24, 48, 96, 192):
        for how, b in (("q25", b_q25), ("q50", b_med), ("q75", b_q75), ("q90", b_q90)):
            r = _roll(lr, w, how)
            out[f"lr_{how}_{w}"] = r
            if how == "q25":
                out[f"d_q25_{w}"] = r - b_q25
            elif how == "q50":
                out[f"d_q50_{w}"] = r - b_med
            elif how == "q75":
                out[f"d_q75_{w}"] = r - b_q75
            else:
                out[f"d_q90_{w}"] = r - b_q90
        out[f"fin_{w}"] = _finite_frac(lr, w)
        out[f"lr_max_{w}"] = _roll(lr, w, "max")
        out[f"d_max_{w}"] = out[f"lr_max_{w}"] - b_q90

    # normalised deltas (by baseline spread)
    for w in (8, 24, 48, 96, 192):
        out[f"z_q25_{w}"] = out[f"d_q25_{w}"] / b_mad
        out[f"z_q50_{w}"] = out[f"d_q50_{w}"] / b_mad

    # ---- trend: recent half vs previous half (both within a 2w window)
    for w in (16, 48, 96):
        m1 = _roll(lr, w, "mean")
        prev = np.concatenate([np.full(w, np.nan), m1[:-w]])
        out[f"trend_{w}"] = m1 - prev
        q1 = _roll(lr, w, "q25")
        qprev = np.concatenate([np.full(w, np.nan), q1[:-w]])
        out[f"trend_q25_{w}"] = q1 - qprev

    # ---- lagged reference (like RiseTracker but several windows): trailing q25 vs older q90
    for w in (32, 64, 96):
        hist = _roll(lr, w, "q90")
        lag = np.concatenate([np.full(w, np.nan), hist[:-w]])
        out[f"rise_{w}"] = _roll(lr, w, "q25") - lag
        out[f"rise_med_{w}"] = _roll(lr, w, "q50") - lag

    # expanding baseline of lr (uses the full clean prefix and past)
    expand_med = pd.Series(lr).expanding(min_periods=20).median().to_numpy()
    out["exp_med"] = expand_med
    out["d_exp_med"] = _roll(lr, 48, "q25") - expand_med

    # ---- sharp / trdiff / zstd relative changes (log scale)
    for nm, arr in (("sharp", sharp), ("trdiff", trdiff), ("zstd", zstd)):
        bm = float(np.nanmedian(arr[B]))
        bmad = float(np.nanmedian(np.abs(arr[B] - bm))) + 0.05
        out[f"{nm}_base"] = np.full(n, bm)
        for w in (24, 96):
            m = _roll(arr, w, "mean")
            out[f"{nm}_d_{w}"] = m - bm
            out[f"{nm}_z_{w}"] = (m - bm) / bmad
            # contrast against the previous window
            prev = np.concatenate([np.full(w, np.nan), m[:-w]])
            out[f"{nm}_trend_{w}"] = m - prev

    names = list(out.keys())
    X = np.column_stack([np.asarray(out[k], dtype=np.float32) for k in names])
    return X, names
