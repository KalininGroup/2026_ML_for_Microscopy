# -*- coding: utf-8 -*-
"""Row-sequence per-row features + causal memory block for Challenge 3.10 (own implementation).

All arrays are (T, ...); feature at row y uses only rows 0..y (baseline normalisation
uses rows 0..99, which are always clean by the challenge spec and are never emitted).
NumPy/SciPy-only; deterministic.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter
from numpy.lib.stride_tricks import sliding_window_view

MIN_ONSET = 103
EPS = 1e-6
LAG = 48          # memory lag (rows) separating "recent" from "old"
WIN = 256         # capped trailing window (rows) for old/peak statistics
CLIP_Z = 12.0     # base z-series clip before memory
N_BASE = 39

# Base feature names in exact output order
BASE_NAMES = [
    # step vs previous row (mode-centred)
    "up_len", "up_exc", "up_long", "down_len", "down_exc", "down_long",
    "up_max", "down_max", "st_q99", "st_q01", "asym", "up_top16",
    # high-region / profile
    "q99_20", "q95_20", "high3_frac", "high3_long", "high1_frac", "z_range",
    # slope
    "grad_max", "grad_rms", "grad_q95",
    # curvature / sharpness at physical scales w = 2,5,10,20,40 nm
    "cur2_pos3", "cur5_pos3", "cur10_pos3", "cur20_pos3", "cur40_pos3", "cur5_neg3",
    # multi-scale Gaussian high-pass RMS (sigma 1,2,4 px)
    "hp1_rms", "hp2_rms", "hp4_rms", "hp14_ratio",
    # trace-retrace / noise / spread
    "tr_q99", "tr_q95", "noise", "z_std",
    # within-row gradient autocorrelation bands (physical lags, nm)
    "acf_4_10", "acf_10_20", "acf_20_30", "acf_30_40",
]
assert len(BASE_NAMES) == N_BASE

# Nonnegative features get log1p; signed ones get signed log1p; acf stays linear.
SIGNED_LOG = {"st_q99", "st_q01", "asym", "hp14_ratio"}
NO_LOG = {"acf_4_10", "acf_10_20", "acf_20_30", "acf_30_40", "high3_frac", "high1_frac"}

MEM_BLOCKS = [
    "f", "last", "f_peakbefore", "rec6_oldpeak", "rec16_oldpeak", "rec32_oldpeak",
    "ema4_oldmean", "ema16_oldmean", "ema64_oldmean", "ema256", "old_mean", "peak_oldpeak",
]
EXTRA_NAMES = ["pitch_is5", "y_frac", "log1p_y", "ctx_noise", "ctx_hp2", "ctx_q99_20",
               "ctx_high3", "ctx_up_exc", "ctx_cur5"]
CTX_RAW_IDX = {  # baseline median over rows 0..99 of these transformed base features
    "ctx_noise": "noise", "ctx_hp2": "hp2_rms", "ctx_q99_20": "q99_20", "ctx_high3": "high3_frac",
    "ctx_up_exc": "up_exc", "ctx_cur5": "cur5_pos3",
}
FEATURE_NAMES = [f"{b}__{m}" for m in MEM_BLOCKS for b in BASE_NAMES] + EXTRA_NAMES
NFEAT = len(FEATURE_NAMES)


def _row_q(a, q):
    """Row-wise quantile of 2D array along axis=1 (no interpolation)."""
    n, nx = a.shape
    k = int(round(q * (nx - 1)))
    k = min(max(k, 0), nx - 1)
    return np.partition(a, k, axis=1)[:, k]


def _longest_run(mask):
    """Longest run of True per row of a bool (n, nx) array."""
    n, nx = mask.shape
    out = np.zeros(n, np.int32)
    m = np.zeros((n, nx + 2), np.int8)
    m[:, 1:-1] = mask
    d = np.diff(m, axis=1)
    for i in range(n):
        s = np.flatnonzero(d[i] == 1)
        if s.size:
            e = np.flatnonzero(d[i] == -1)
            out[i] = int((e - s).max())
    return out


def _topk_mean(a, k):
    """Mean of k largest values per row."""
    k = min(k, a.shape[1])
    idx = a.shape[1] - k
    part = np.partition(a, idx, axis=1)[:, idx:]
    return part.mean(axis=1)


def base_row_features(trace, retrace, pitch):
    """Raw RowFeatures (T, 40) float64 from raw trace/retrace rows."""
    T = np.asarray(trace, np.float64)
    R = np.asarray(retrace, np.float64)
    n, nx = T.shape
    pitch = float(pitch)
    d = T - R
    off = np.median(d, axis=1)
    dd = d - off[:, None]
    sig = np.maximum(1.4826 * np.median(np.abs(dd), axis=1) / np.sqrt(2.0), 0.02)
    z = np.minimum(T, R + off[:, None])
    zp = np.pad(z, ((0, 0), (1, 1)), mode="edge")
    zs = 0.25 * zp[:, :-2] + 0.5 * zp[:, 1:-1] + 0.25 * zp[:, 2:]

    # ---- row-to-row step, mode-centred ----
    st_raw = np.empty_like(zs)
    st_raw[0] = 0.0
    st_raw[1:] = zs[1:] - zs[:-1]
    ss = np.sort(st_raw, axis=1)
    k30 = max(1, int(round(0.30 * nx)))
    w30 = ss[:, k30:] - ss[:, :-k30]
    idx = np.argmin(w30, axis=1)
    ar = np.arange(n)
    mode = 0.5 * (ss[ar, idx] + ss[ar, idx + k30])
    st = st_raw - mode[:, None]

    lim = np.maximum(5.0 * sig, 0.3)
    upm = st > lim[:, None]
    dnm = st < -lim[:, None]
    up_pos = np.maximum(st - lim[:, None], 0.0)
    dn_pos = np.maximum(-st - lim[:, None], 0.0)
    up_len = upm.sum(axis=1) * pitch
    up_exc = up_pos.sum(axis=1) * pitch
    down_len = dnm.sum(axis=1) * pitch
    down_exc = dn_pos.sum(axis=1) * pitch
    up_long = _longest_run(upm) * pitch
    down_long = _longest_run(dnm) * pitch
    up_max = np.maximum(st.max(axis=1), 0.0)
    down_max = np.maximum(-st.min(axis=1), 0.0)
    st_q99 = _row_q(st, 0.99)
    st_q01 = _row_q(st, 0.01)
    asym = np.log1p(up_exc) - np.log1p(down_exc)
    top = np.partition(up_pos, nx - 16, axis=1)[:, nx - 16:]
    up_top16 = top.sum(axis=1) * pitch

    # ---- high regions / profile ----
    p20 = _row_q(zs, 0.20)
    p50 = _row_q(zs, 0.50)
    p95 = _row_q(zs, 0.95)
    p99 = _row_q(zs, 0.99)
    q99_20 = p99 - p20
    q95_20 = p95 - p20
    hi3 = zs > (p20[:, None] + 3.0)
    high3_frac = hi3.mean(axis=1) * 100.0
    high3_long = _longest_run(hi3) * pitch
    high1_frac = (zs > (p20[:, None] + 1.0)).mean(axis=1) * 100.0
    z_range = zs.max(axis=1) - zs.min(axis=1)

    # ---- slope ----
    g = np.diff(zs, axis=1)
    ag = np.abs(g)
    grad_max = ag.max(axis=1)
    grad_rms = np.sqrt(np.mean(g * g, axis=1))
    grad_q95 = _row_q(ag, 0.95)

    # ---- curvature / sharpness at physical scales ----
    cur = {}
    for w_nm in (2, 5, 10, 20, 40):
        l = max(1, int(round(w_nm / pitch)))
        c = zs[:, l:-l] - 0.5 * (zs[:, 2 * l:] + zs[:, :-2 * l])
        m = c.shape[1]
        k3 = max(0, m - 3)
        cur[w_nm] = (c, k3)
    cur2 = np.maximum(np.partition(cur[2][0], cur[2][1], axis=1)[:, cur[2][1]], 0.0)
    cur5 = np.maximum(np.partition(cur[5][0], cur[5][1], axis=1)[:, cur[5][1]], 0.0)
    cur10 = np.maximum(np.partition(cur[10][0], cur[10][1], axis=1)[:, cur[10][1]], 0.0)
    cur20 = np.maximum(np.partition(cur[20][0], cur[20][1], axis=1)[:, cur[20][1]], 0.0)
    cur40 = np.maximum(np.partition(cur[40][0], cur[40][1], axis=1)[:, cur[40][1]], 0.0)
    neg5 = -cur[5][0]
    cur5_neg = np.maximum(np.partition(neg5, cur[5][1], axis=1)[:, cur[5][1]], 0.0)

    # ---- multi-scale Gaussian high-pass ----
    hp = {}
    for s in (1, 2, 4):
        h = z - gaussian_filter1d(z, s, axis=1, mode="nearest")
        hp[s] = np.sqrt(np.mean(h * h, axis=1))
    hp14_ratio = np.log((hp[1] + 1e-3) / (hp[4] + 1e-3))

    # ---- trace-retrace / noise / spread ----
    ad = np.abs(dd)
    tr_q99 = _row_q(ad, 0.99)
    tr_q95 = _row_q(ad, 0.95)
    z_std = z.std(axis=1)

    # ---- gradient autocorrelation bands ----
    gg = g - g.mean(axis=1, keepdims=True)
    nfft = gg.shape[1]
    F = np.fft.rfft(gg, axis=1)
    P = F.real * F.real + F.imag * F.imag
    acf = np.fft.irfft(P, n=nfft, axis=1)
    acf = acf / np.maximum(acf[:, :1], EPS)
    bands = []
    for lo_nm, hi_nm in ((4, 10), (10, 20), (20, 30), (30, 40)):
        lo = max(1, int(round(lo_nm / pitch)))
        hi = max(lo, int(round(hi_nm / pitch)))
        hi = min(hi, nfft - 1)
        bands.append(acf[:, lo:hi + 1].mean(axis=1))

    cols = [up_len, up_exc, up_long, down_len, down_exc, down_long, up_max, down_max,
            st_q99, st_q01, asym, up_top16,
            q99_20, q95_20, high3_frac, high3_long, high1_frac, z_range,
            grad_max, grad_rms, grad_q95,
            cur2, cur5, cur10, cur20, cur40, cur5_neg,
            hp[1], hp[2], hp[4], hp14_ratio,
            tr_q99, tr_q95, sig, z_std] + bands
    X = np.column_stack(cols).astype(np.float64)
    return X


def transform_base(Xraw):
    """Monotone compression: log1p / signed log1p / identity."""
    X = np.array(Xraw, dtype=np.float64, copy=True)
    for j, nm in enumerate(BASE_NAMES):
        if nm in NO_LOG:
            continue
        v = X[:, j]
        if nm in SIGNED_LOG:
            X[:, j] = np.sign(v) * np.log1p(np.abs(v))
        else:
            X[:, j] = np.log1p(np.maximum(v, 0.0))
    return X


def scan_baseline_stats(Xt, base_rows=100):
    """Median and MAD over rows 0..base_rows-1 for each transformed feature."""
    b = Xt[:base_rows]
    med = np.median(b, axis=0)
    mad = 1.4826 * np.median(np.abs(b - med[None, :]), axis=0)
    return med, mad


def compute_floors(mad_list, q=0.10, min_floor=0.01):
    """Floors from a list of per-scan baseline MAD vectors (n, N_BASE)."""
    M = np.asarray(mad_list, dtype=np.float64)
    fl = np.quantile(M, q, axis=0)
    return np.maximum(fl, min_floor)


def normalize_base(Xt, floors):
    """Per-scan first-100 robust z-score (causal for y>=100), clipped +-CLIP_Z."""
    med, mad = scan_baseline_stats(Xt)
    scale = np.maximum(mad, floors)
    z = (Xt - med[None, :]) / scale[None, :]
    z = np.clip(z, -CLIP_Z, CLIP_Z)
    return z.astype(np.float32), med, mad


def _causal_window_stats(z, W):
    """Rolling max and mean over trailing W rows (inclusive), per column of z (T,F)."""
    T, F = z.shape
    out_max = np.empty_like(z)
    out_mean = np.empty_like(z)
    for j in range(F):
        x = z[:, j].astype(np.float64)
        xp = np.concatenate([np.full(W - 1, x[0]), x])
        sw = sliding_window_view(xp, W)  # (T, W), window [y-W+1 .. y]
        out_max[:, j] = sw.max(axis=1)
        out_mean[:, j] = sw.mean(axis=1)
    return out_max, out_mean


def _ema(x, span):
    a = 2.0 / (span + 1.0)
    y, _ = lfilter([a], [1.0, -(1.0 - a)], x, zi=[(1.0 - a) * x[0]])
    return y


def memory_features(z, y_abs=None, pitch=1.0, ctx_med=None):
    """Causal memory block on normalized base series z (T, N_BASE).

    Returns (T, NFEAT) float32. y_abs: detector row indices aligned with rows of z
    (default 0..T-1). ctx_med: baseline median vector (N_BASE,) in transformed space.
    """
    z = np.asarray(z, np.float64)
    T, F = z.shape
    if y_abs is None:
        y_abs = np.arange(T, dtype=np.float64)
    else:
        y_abs = np.asarray(y_abs, np.float64)
    # trailing windows including current row: windows of size W over [y-W+1..y]
    max6, _ = _causal_window_stats(z, 6)
    max16, _ = _causal_window_stats(z, 16)
    max32, _ = _causal_window_stats(z, 32)
    maxW, meanW = _causal_window_stats(z, WIN)       # includes current row
    # peak_before: max over [y-WIN .. y-1]; shift windowed max by one row, pad with z[0]
    def shifted_prev(a):
        b = np.empty_like(a)
        b[0] = a[0]
        b[1:] = a[:-1]
        return b
    maxW_prev = shifted_prev(maxW)                   # includes rows up to y-1 (if start at 0)
    # For y<WIN, maxW includes rows 0..y; maxW_prev should be max rows 0..y-1. Build exact:
    # use sliding window on padded-left with z[0]? For y small, b[1:]=a[:-1] gives window
    # [y-WIN .. y-1] which for y<WIN is max(z[0..y-1]) because leading pad uses z[0]. Exact.
    last = np.empty_like(z)
    last[0] = 0.0
    last[1:] = z[1:] - z[:-1]
    peak_before = z - maxW_prev
    ema4 = np.column_stack([_ema(z[:, j], 4) for j in range(F)])
    ema16 = np.column_stack([_ema(z[:, j], 16) for j in range(F)])
    ema64 = np.column_stack([_ema(z[:, j], 64) for j in range(F)])
    ema256 = np.column_stack([_ema(z[:, j], 256) for j in range(F)])

    # old window: rows [max(0, y-WIN+1) .. y-LAG] (at most WIN-LAG = 208 rows);
    # for y < LAG use rows 0..y (lag convention used throughout this module).
    # zpad pads the left so index LAG+i refers to z[i].
    zpad = np.concatenate([np.repeat(z[:1], LAG, axis=0), z], axis=0)
    old_max = np.empty_like(z)
    old_mean = np.empty_like(z)
    for y in range(T):
        end = LAG + y  # index in zpad of row y; old rows end at end-LAG inclusive
        if y < LAG:
            seg = zpad[LAG:end + 1]
            old_max[y] = seg.max(axis=0)
            old_mean[y] = seg.mean(axis=0)
        else:
            start = end - LAG - WIN + 1
            if start < 0:
                start = 0
            seg = zpad[LAG + start:end - LAG + 1]
            old_max[y] = seg.max(axis=0)
            old_mean[y] = seg.mean(axis=0)
    rec6 = max6 - old_max
    rec16 = max16 - old_max
    rec32 = max32 - old_max
    e4 = ema4 - old_mean
    e16 = ema16 - old_mean
    e64 = ema64 - old_mean
    # peak over union(old window, last 256 rows) minus old_peak -> always >= 0
    peak_old = np.maximum(maxW, old_max) - old_max

    blocks = [z, last, peak_before, rec6, rec16, rec32, e4, e16, e64, ema256, old_mean, peak_old]
    mem = np.concatenate([b.astype(np.float32) for b in blocks], axis=1)
    # extras (9); y context saturates at the longest strip row so real late rows
    # (y > 383) share the stationary context seen by training strips.
    y_eff = np.minimum(y_abs, 383.0)
    pitch_is5 = np.full((T, 1), 1.0 if pitch > 2.5 else 0.0, np.float32)
    y_frac = (y_eff / 1024.0).astype(np.float32)[:, None]
    log1p_y = (np.log1p(y_eff) / 7.0).astype(np.float32)
    if ctx_med is None:
        ctx_med = np.zeros(F)
    ctx = []
    ctx_med = np.asarray(ctx_med, dtype=np.float32)
    for nm in EXTRA_NAMES[3:]:
        j = BASE_NAMES.index(CTX_RAW_IDX[nm])
        ctx.append(np.full((T, 1), float(ctx_med[j]), np.float32))
    extras = np.concatenate([pitch_is5, y_frac, log1p_y[:, None]] + ctx, axis=1)
    X = np.concatenate([mem, extras], axis=1).astype(np.float32)
    X[~np.isfinite(X)] = 0.0
    return X


def scan_features(trace, retrace, pitch, floors, base_rows=100):
    """Full causal feature matrix (T, NFEAT) for one scan."""
    Xraw = base_row_features(trace, retrace, pitch)
    Xt = transform_base(Xraw)
    z, med, mad = normalize_base(Xt, floors)
    X = memory_features(z, y_abs=np.arange(len(z)), pitch=pitch, ctx_med=med)
    return X


def base_mad_vector(trace, retrace, pitch, base_rows=100):
    """Per-scan baseline MAD vector (transformed units) used to derive floors."""
    Xt = transform_base(base_row_features(trace, retrace, pitch))
    med, mad = scan_baseline_stats(Xt, base_rows=base_rows)
    return mad, med
