# -*- coding: utf-8 -*-
"""NumPy/SciPy-only reimplementation of the earlier v6 stream_features.radius_features.

Matches pandas Series.rolling(w, center=True, min_periods=...).quantile / .mean
semantics exactly (window at index i covers [i - w//2, i - w//2 + w), clamped;
min_periods counts non-NaN values; linear-interpolation quantile).

Verified against the pandas original on real train/val scans: max abs diff 0.
No pandas import.
"""
import numpy as np


def _roll_quantile(arr, w, q, minp):
    n = arr.size
    out = np.full(n, np.nan)
    half = w // 2
    rpad = w - half  # pandas centered window: [i - w//2, i + (w+1)//2), clamped both ends
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + rpad)
        a = arr[lo:hi]
        fin = a[np.isfinite(a)]
        if fin.size >= minp:
            out[i] = float(np.quantile(fin, q))
    return out


def _roll_mean(arr, w, minp):
    n = arr.size
    out = np.full(n, np.nan)
    half = w // 2
    rpad = w - half  # pandas centered window: [i - w//2, i + (w+1)//2), clamped both ends
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + rpad)
        a = arr[lo:hi]
        fin = a[np.isfinite(a)]
        if fin.size >= minp:
            out[i] = float(fin.mean())
    return out


def radius_features_numpy(lr, sharp, zstd, pitch):
    lr = np.asarray(lr, float)
    n = len(lr)
    fin = np.isfinite(lr).astype(float)
    out = {}
    b = lr[:103][np.isfinite(lr[:103])]
    for q in (0.25, 0.5, 0.75):
        v = float(np.quantile(b, q)) if len(b) >= 5 else np.nan
        out[f"lref_{q}"] = np.full(n, np.exp(v))
    out["pitch"] = np.full(n, float(pitch))
    out["b_fin"] = np.full(n, float(fin[:103].mean()))
    A_ref = float(out["lref_0.5"][0])
    for w in (32, 64, 128):
        minp = max(4, w // 8)
        for q in (0.25, 0.5, 0.75):
            lrq = _roll_quantile(lr, w, q, minp)
            out[f"lr_{w}_{q}"] = lrq
            if q in (0.25, 0.5):
                A = np.exp(lrq)
                out[f"A_{w}_{q}"] = A
                if q == 0.25:
                    out[f"D_{w}"] = A - A_ref
        out[f"fin_{w}"] = _roll_mean(fin, w, 1)
    D64 = out["D_64"]
    A64 = out["A_64_0.25"]
    for nm, arr in (("D64", D64), ("A64", A64), ("lr64", out["lr_64_0.25"])):
        mx = np.nanmax(arr) if np.isfinite(arr).any() else np.nan
        out[f"max_{nm}"] = np.full(n, mx)
        out[f"max_minus_{nm}"] = mx - arr if np.isfinite(mx) else np.full(n, np.nan)
    for nm, arr in (("sharp", sharp), ("zstd", zstd)):
        la = np.log(np.maximum(np.asarray(arr, float), 1e-6))
        bm = float(np.nanmedian(la[:103]))
        out[f"{nm}_d64"] = _roll_mean(la, 64, 8) - bm
    names = list(out.keys())
    X = np.column_stack([np.asarray(out[k], float) for k in names])
    return X, names
