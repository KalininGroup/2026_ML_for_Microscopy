# -*- coding: utf-8 -*-
"""Causal cross-row shifted-correlation ghost features (v2) for double-tip (class 3).

For each row y and lag (k, d) in the physical annulus (4 <= hypot(k,d)*pitch <= 40.5 nm):
  H_y = high-pass (sigma 2 px) quadratic-detrended trace/retrace average row (unit norm)
  P_y = max(H_y, 0) unit norm;  N_y = max(-H_y, 0) unit norm
  G_y(k,d) = corr(H_y(x), H_{y-k}(x-d))                 (cross-row shifted correlation)
  A_y(k,d) = corr(P_y(x), P_{y-k}(x-d))                 (positive-bump correlation)
  B_y(k,d) = corr(N_y(x), N_{y-k}(x-d))                 (negative-dip correlation)
  D_y(k,d) = A_y - B_y                                  (one-sidedness / ghost asymmetry)
k = 0 gives within-row autocorrelation.  k>0 with signed d covers dv>0 (ghost from a past
row) and dv<0 (matched when the direct feature row arrives |dv| rows later).

Per-lag baseline (mu, sd) from clean early rows 4..102; per-row spatial robust z across lags;
2-block persistence scores (block B=16/24: min of consecutive block means).

NumPy/SciPy-only; deterministic; strictly causal (row y uses rows <= y and baseline <= 102).
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.fft import rfft, irfft

NFFT = 1152
MIN_ONSET = 103
BLK = (16, 24)
FLOOR = 0.05
SIG_HP = 2.0
BASE = slice(4, 103)


def _detrend_rows(rows):
    """Quadratic + median detrending per row (same family as expert_310)."""
    n, nx = rows.shape
    x = np.linspace(-1.0, 1.0, nx)
    B = np.stack([np.ones(nx), x, x * x], axis=1)
    coef, *_ = np.linalg.lstsq(B, rows.T, rcond=None)  # (3, n)
    out = rows - (B @ coef).T
    out -= np.median(out, axis=1, keepdims=True)
    return out


def build_lags(pitch):
    D = min(40, int(np.ceil(40.0 / pitch)))
    ks, ds = [], []
    for k in range(0, D + 1):
        for d in range(-D, D + 1):
            if k == 0 and d == 0:
                continue
            r = np.hypot(k, d) * pitch
            if 4.0 <= r <= 40.5:
                ks.append(k); ds.append(d)
    ks = np.array(ks, np.int16); ds = np.array(ds, np.int16)
    groups = []
    for k in range(0, D + 1):
        idx = np.flatnonzero(ks == k)
        if idx.size:
            groups.append((k, idx, ds[idx]))
    return ks, ds, groups


def _norm_rows(a):
    nrm = np.sqrt((a * a).sum(axis=1, keepdims=True))
    return (a / np.maximum(nrm, 1e-9)).astype(np.float32)


def ghost2_feats(trace, retrace, pitch):
    """Returns dict of (1024,) float32 arrays (plus lag metadata small arrays)."""
    tr = np.asarray(trace, np.float64); rt = np.asarray(retrace, np.float64)
    ny, nx = tr.shape
    avg = 0.5 * (tr + rt)
    det = _detrend_rows(avg)
    H = det - gaussian_filter1d(det, SIG_HP, axis=1, mode="nearest")
    H -= H.mean(axis=1, keepdims=True)
    P = np.maximum(H, 0.0); N = np.maximum(-H, 0.0)
    Uh = _norm_rows(H); Up = _norm_rows(P); Un = _norm_rows(N)
    Fh = rfft(Uh, n=NFFT, axis=1, workers=1)
    Fp = rfft(Up, n=NFFT, axis=1, workers=1)
    Fn = rfft(Un, n=NFFT, axis=1, workers=1)

    ks, ds, groups = build_lags(pitch)
    NL = len(ks)
    G = np.zeros((ny, NL), np.float32)
    A = np.zeros((ny, NL), np.float32)
    Bm = np.zeros((ny, NL), np.float32)
    for k, idx, dk in groups:
        if k == 0:
            cg = irfft(Fh * np.conj(Fh), n=NFFT, axis=1, workers=1)
            ca = irfft(Fp * np.conj(Fp), n=NFFT, axis=1, workers=1)
            cb = irfft(Fn * np.conj(Fn), n=NFFT, axis=1, workers=1)
            sl = slice(0, ny)
        else:
            cg = irfft(Fh[k:] * np.conj(Fh[:-k]), n=NFFT, axis=1, workers=1)
            ca = irfft(Fp[k:] * np.conj(Fp[:-k]), n=NFFT, axis=1, workers=1)
            cb = irfft(Fn[k:] * np.conj(Fn[:-k]), n=NFFT, axis=1, workers=1)
            sl = slice(k, ny)
        cols = np.where(dk >= 0, dk, NFFT + dk)
        G[sl, idx] = cg[:, cols].astype(np.float32)
        A[sl, idx] = ca[:, cols].astype(np.float32)
        Bm[sl, idx] = cb[:, cols].astype(np.float32)
    D = A - Bm
    out = {"k_arr": ks, "d_arr": ds}
    d2 = np.abs(ds) >= 2
    # lags with nonzero lateral shift or k>=2 (ghost can't be at zero lag)
    out["k_arr"] = ks; out["d_arr"] = ds

    def z_from_base(Q):
        mu = Q[BASE].mean(axis=0, keepdims=True)
        sd = Q[BASE].std(axis=0, keepdims=True)
        return (Q - mu) / (sd + FLOOR)

    def s_row(Q):
        med = np.median(Q, axis=1, keepdims=True)
        mad = 1.4826 * np.median(np.abs(Q - med), axis=1, keepdims=True)
        return (Q - med) / (mad + FLOOR)

    def max_stats(S, y0=0, mask=None, top2=False):
        """Per-row max, argmax k/d (and optional second-highest) over lags for rows >= y0."""
        n = S.shape[0]
        mx = np.full(n, -1e9, np.float32)
        ak = np.zeros(n, np.int16); ad = np.zeros(n, np.int16)
        t2 = np.full(n, -1e9, np.float32)
        if mask is None:
            Sm = S; kk = ks; dd = ds
        else:
            Sm = S[:, mask]; kk = ks[mask]; dd = ds[mask]
        ymax = min(n, Sm.shape[0])
        sub = Sm[y0:ymax]
        if sub.shape[1] == 0:
            return mx, ak, ad, t2
        j = sub.argmax(axis=1)
        rows = np.arange(sub.shape[0])
        mx[y0:ymax] = sub[rows, j]
        ak[y0:ymax] = kk[j]; ad[y0:ymax] = dd[j]
        if top2 and sub.shape[1] >= 2:
            part = np.partition(sub, -2, axis=1)
            t2[y0:ymax] = part[:, -2]
        return mx, ak, ad, t2

    def block_stats(S, B, y0):
        """min of two consecutive B-row block means; returns score matrix (ny, NL) for y>=y0."""
        n = S.shape[0]
        cs = np.zeros((n + 1, S.shape[1]), np.float32)
        np.cumsum(S, axis=0, dtype=np.float32, out=cs[1:])
        y = np.arange(n)
        b2 = np.zeros((n, S.shape[1]), np.float32)
        b1 = np.zeros((n, S.shape[1]), np.float32)
        ok2 = y >= max(y0, B - 1)
        ok1 = y >= max(y0, 2 * B - 1)
        if ok2.any():
            yy = y[ok2]
            b2[ok2] = (cs[yy + 1] - cs[yy + 1 - B]) * (1.0 / B)
        if ok1.any():
            yy = y[ok1]
            b1[ok1] = (cs[yy + 1 - B] - cs[yy + 1 - 2 * B]) * (1.0 / B)
        outS = np.minimum(b1, b2)
        outS[:max(y0, 2 * B - 1)] = -1e9
        return outS

    for qname, Q in (("G", G), ("A", A), ("D", D)):
        for tname, S in (("z", z_from_base(Q)), ("s", s_row(Q))):
            if tname == "s" and qname == "A":
                continue  # keep cost down: asymmetric positive part only in baseline-z form
            # per-row level stats
            mx, ak, ad, t2 = max_stats(S, y0=MIN_ONSET, top2=True)
            out[f"{qname}_{tname}_rmax"] = mx
            out[f"{qname}_{tname}_rargk"] = ak
            out[f"{qname}_{tname}_rargd"] = ad
            out[f"{qname}_{tname}_rtop2"] = t2
            out[f"{qname}_{tname}_rmean"] = S.mean(axis=1).astype(np.float32)
            # subset |d|>=2
            mx2, ak2, ad2, _ = max_stats(S, y0=MIN_ONSET, mask=d2)
            out[f"{qname}_{tname}_rmax_d2"] = mx2
            out[f"{qname}_{tname}_rargk_d2"] = ak2
            out[f"{qname}_{tname}_rargd_d2"] = ad2
            # 2-block persistence
            for B in BLK:
                SB = block_stats(S, B, MIN_ONSET)
                m, akb, adb, t2b = max_stats(SB, y0=MIN_ONSET, top2=(B == 24))
                out[f"{qname}_{tname}_b{B}_max"] = m
                out[f"{qname}_{tname}_b{B}_argk"] = akb
                out[f"{qname}_{tname}_b{B}_argd"] = adb
                out[f"{qname}_{tname}_b{B}_top2"] = t2b
                m2, akb2, adb2, _ = max_stats(SB, y0=MIN_ONSET, mask=d2)
                out[f"{qname}_{tname}_b{B}_max_d2"] = m2
                out[f"{qname}_{tname}_b{B}_argk_d2"] = akb2
                out[f"{qname}_{tname}_b{B}_argd_d2"] = adb2
    return out


def batch_one(args):
    split, sid, pitch, raw_path, out_path = args
    import os
    if os.path.exists(out_path):
        return sid, 0.0
    import time
    t0 = time.time()
    z = np.load(raw_path)
    out = ghost2_feats(z["trace"], z["retrace"], float(pitch))
    np.savez_compressed(out_path, **out)
    return sid, time.time() - t0


if __name__ == "__main__":
    import json, sys, time
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path
    WS = Path(__file__).resolve().parents[3]
    V7 = WS / "attack" / "v7"
    CACHE = V7 / "cache"
    outdir = CACHE / "ghost2"
    outdir.mkdir(exist_ok=True)
    splits = sys.argv[1:] or ["train", "val"]
    jobs = []
    for split in splits:
        man = json.load(open(WS / f"data/extracted/data/release/{split}/manifest_{split}.json"))
        for e in man:
            sid = e["scan_id"]
            jobs.append((split, sid, float(e["pixel_size_nm"]),
                         str(WS / f"cache/raw/{split}_{sid}.npz"),
                         str(outdir / f"{split}_{sid}.npz")))
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=2) as ex:
        for i, (sid, dt) in enumerate(ex.map(batch_one, jobs, chunksize=1)):
            if i % 10 == 0 or i == len(jobs) - 1:
                print(i, sid, round(dt, 2), round(time.time() - t0, 1), flush=True)
