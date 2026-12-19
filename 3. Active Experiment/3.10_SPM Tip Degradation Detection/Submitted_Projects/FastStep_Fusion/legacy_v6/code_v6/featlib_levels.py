# -*- coding: utf-8 -*-
"""Causal features derived from the 12 residual levels + noise sigma (complements featlib_synth)."""
import numpy as np
import pandas as pd


def build_level_features(levels, sigma, n=None):
    levels = np.asarray(levels, float)
    sigma = np.asarray(sigma, float)
    n = len(sigma) if n is None else int(n)
    thr = np.maximum(5.0 * sigma, 0.25)
    r = levels / thr[:, None]  # (n, 12) ratio to threshold
    r[~np.isfinite(levels)] = np.nan
    out = {}
    W = (32, 96)
    for w in W:
        for i in range(12):
            s = pd.Series(r[:, i]).rolling(w, min_periods=max(3, w // 8)).mean().to_numpy()
            out[f"rlv_{w}_{i}"] = s
    B = slice(0, min(100, n))
    for i in range(12):
        b = r[B, i]; b = b[np.isfinite(b)]
        bm = float(b.mean()) if len(b) >= 3 else np.nan
        out[f"drlv32_{i}"] = out[f"rlv_32_{i}"] - bm
        out[f"drlv96_{i}"] = out[f"rlv_96_{i}"] - bm
    fin = np.isfinite(r)
    cnt = fin.sum(axis=1).astype(float); cnt[cnt == 0] = np.nan
    out["rung_cnt_32"] = pd.Series(cnt).rolling(32, min_periods=4).mean().to_numpy()
    rmax = np.where(fin, r, -np.inf).max(axis=1); rmax[~fin.any(axis=1)] = np.nan
    rmax = np.where(np.isfinite(rmax), rmax, np.nan)
    out["rung_max_32"] = pd.Series(rmax).rolling(32, min_periods=4).mean().to_numpy()
    bmax = rmax[B]; bmax = bmax[np.isfinite(bmax)]
    bm = float(bmax.mean()) if len(bmax) >= 3 else np.nan
    out["drung_max_32"] = out["rung_max_32"] - bm
    # sum of rung ratios (integrated residual shape) rolling 32 vs baseline
    rsum = np.where(fin, r, 0.0).sum(axis=1)
    rsum[~fin.any(axis=1)] = np.nan
    out["rung_sum_32"] = pd.Series(rsum).rolling(32, min_periods=4).mean().to_numpy()
    bs = rsum[B]; bs = bs[np.isfinite(bs)]
    out["drung_sum_32"] = out["rung_sum_32"] - (float(bs.mean()) if len(bs) >= 3 else np.nan)
    names = list(out.keys())
    X = np.column_stack([np.asarray(out[k], dtype=np.float32) for k in names])
    return X, names
