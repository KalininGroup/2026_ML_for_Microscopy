# -*- coding: utf-8 -*-
"""Shared feature functions for the 3.10 submission detector."""
import numpy as np
import pandas as pd

MIN_ONSET = 103
N_LVL = 12


def nanq(a, q):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return float(np.quantile(a, q)) if len(a) >= 3 else np.nan


def nanmean(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else np.nan


def cls_features(d, ystar, pitch, ytrig=None):
    """Anchor-aligned scan-level features from per-line arrays."""
    n = len(d["lr"])
    lr = d["lr"].astype(float); levels = d["levels"].astype(float)
    sharp = np.log(np.maximum(d["sharp"].astype(float), 1e-6))
    trdiff = np.log(np.maximum(d["trdiff"].astype(float), 1e-6))
    zstd = np.log(np.maximum(d["zstd"].astype(float), 1e-6))
    sigma = np.log(np.maximum(d["sigma"].astype(float), 1e-6))
    out = {}
    B = slice(0, min(MIN_ONSET, n))
    b_med = nanq(lr[B], 0.5); b_q25 = nanq(lr[B], 0.25); b_q90 = nanq(lr[B], 0.9)
    b_mad = nanq(np.abs(lr[B] - b_med), 0.5)
    b_mad = b_mad if np.isfinite(b_mad) else 0.2
    out["b_med"] = b_med; out["b_fin"] = float(np.isfinite(lr[B]).mean()); out["pitch"] = float(pitch)
    ystar = int(ystar)
    if ystar < 0:
        ystar = 512
    pre_lo = max(0, ystar - 96)
    pre = slice(pre_lo, ystar)
    # anchor-aligned windows after trigger
    wins = [("w1", 0, 16), ("w2", 16, 64), ("w3", 64, 160), ("w4", 160, 400), ("w5", 400, 1024)]
    prev = None
    for nm, a, b in wins:
        sl = slice(min(n, ystar + a), min(n, ystar + b))
        if sl.start >= n or sl.stop - sl.start < 4:
            out[f"{nm}_rise_mean"] = np.nan; out[f"{nm}_rise_q25"] = np.nan
            out[f"{nm}_rise_med"] = np.nan; out[f"{nm}_fin"] = np.nan
            continue
        seg = lr[sl]
        out[f"{nm}_rise_mean"] = nanmean(seg) - b_med
        out[f"{nm}_rise_q25"] = nanq(seg, 0.25) - b_q25
        out[f"{nm}_rise_med"] = nanq(seg, 0.5) - b_med
        out[f"{nm}_fin"] = float(np.isfinite(seg).mean())
    out["jump_vs_growth"] = out.get("w1_rise_mean", np.nan) - out.get("w3_rise_mean", np.nan)
    out["growth_w3_w1"] = out.get("w3_rise_mean", np.nan) - out.get("w1_rise_mean", np.nan)
    out["end_rise_med"] = nanq(lr[max(0, n - 96):], 0.5) - b_med
    out["end_rise_q25"] = nanq(lr[max(0, n - 96):], 0.25) - b_q25
    out["rise_norm_w2"] = (nanmean(lr[min(n, ystar + 16):min(n, ystar + 64)]) - b_med) / b_mad if b_mad > 0 else np.nan
    out["pre_med_minus_base"] = nanq(lr[pre], 0.5) - b_med
    # slope in first 128 lines after trigger (nan-aware least squares on finite)
    seg = lr[ystar:min(n, ystar + 128)]
    idx = np.flatnonzero(np.isfinite(seg))
    if len(idx) >= 8:
        x = idx / 128.0; y = seg[idx]
        out["slope128"] = float(np.polyfit(x, y, 1)[0])
    else:
        out["slope128"] = np.nan
    # level deltas at each rung (post vs early baseline)
    lr_pre_base = levels[B]; lr_post = levels[min(n, ystar + 16):]
    for i in range(N_LVL):
        a = nanmean(lr_post[:, i]); b = nanmean(lr_pre_base[:, i])
        out[f"lev_d_{i}"] = a - b
        out[f"lev_post_{i}"] = a
    # sharp / trdiff / zstd / sigma deltas
    for nm, arr in (("sharp", sharp), ("trdiff", trdiff), ("zstd", zstd), ("sigma", sigma)):
        post = slice(min(n, ystar + 16), n)
        out[f"{nm}_d_base"] = nanmean(arr[post]) - nanmean(arr[B])
        out[f"{nm}_d_pre"] = nanmean(arr[post]) - nanmean(arr[pre])
    out["ystar_frac"] = ystar / 1024.0
    return out


def radius_features(lr, sharp, zstd, pitch):
    lr = np.asarray(lr, float)
    n = len(lr)
    S = pd.Series(lr)
    fin = np.isfinite(lr).astype(float)
    out = {}
    b = lr[:103][np.isfinite(lr[:103])]
    for q in (0.25, 0.5, 0.75):
        v = float(np.quantile(b, q)) if len(b) >= 5 else np.nan
        out[f"lref_{q}"] = np.full(n, np.exp(v))
    out["pitch"] = np.full(n, float(pitch))
    out["b_fin"] = np.full(n, float(fin[:103].mean()))
    A_ref = float(out["lref_0.5"][0])
    first = True
    for w in (32, 64, 128):
        r = S.rolling(w, center=True, min_periods=max(4, w // 8))
        for q in (0.25, 0.5, 0.75):
            lrq = r.quantile(q).to_numpy()
            out[f"lr_{w}_{q}"] = lrq
            if q in (0.25, 0.5):
                A = np.exp(lrq)
                out[f"A_{w}_{q}"] = A
                if q == 0.25:
                    out[f"D_{w}"] = A - A_ref
        out[f"fin_{w}"] = pd.Series(fin).rolling(w, center=True, min_periods=1).mean().to_numpy()
    # scan-level summaries
    D64 = out["D_64"]
    A64 = out["A_64_0.25"]
    for nm, arr in (("D64", D64), ("A64", A64), ("lr64", out["lr_64_0.25"])):
        mx = np.nanmax(arr) if np.isfinite(arr).any() else np.nan
        out[f"max_{nm}"] = np.full(n, mx)
        out[f"max_minus_{nm}"] = mx - arr if np.isfinite(mx) else np.full(n, np.nan)
    # sharp / zstd relative change (centered)
    for nm, arr in (("sharp", sharp), ("zstd", zstd)):
        la = np.log(np.maximum(np.asarray(arr, float), 1e-6))
        s = pd.Series(la)
        bm = float(np.nanmedian(la[:103]))
        out[f"{nm}_d64"] = s.rolling(64, center=True, min_periods=8).mean().to_numpy() - bm
    names = list(out.keys())
    X = np.column_stack([np.asarray(out[k], float) for k in names])
    return X, names
