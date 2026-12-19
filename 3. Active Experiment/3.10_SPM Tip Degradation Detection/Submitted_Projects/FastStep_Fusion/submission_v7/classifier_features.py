# -*- coding: utf-8 -*-
"""Trigger-aligned 4-class feature extraction for Challenge 3.10 v7.

Given the per-line arrays collected during a scan and the trigger anchor j
(first line with p_fused >= TAU, or argmax p_fused if untriggered; clamped to
[103, 1020]), compute a fixed-length named feature vector.  All features use
rows <= 1023 (the classifier runs once, at the last line) and only rows around
the anchor; the anchor itself is causal.

Shared by offline training and the streaming detector (submission_v7/detector_v7.py).
"""
import warnings
import numpy as np

warnings.filterwarnings("ignore", message="Mean of empty slice")

MIN_ONSET = 103
MAX_ANCHOR = 1020
W_PRE = (-96, 0)
WINS = ((0, 16), (16, 64), (64, 160), (160, 400))
WIN_NAMES = ("w1", "w2", "w3", "w4")


def _nanstat(a, how):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return np.nan
    if how == "mean":
        return float(a.mean())
    if how == "med":
        return float(np.median(a))
    if how == "q25":
        return float(np.quantile(a, 0.25))
    if how == "max":
        return float(a.max())
    if how == "min":
        return float(a.min())
    if how == "fin":
        return float(a.size)
    raise ValueError(how)


def _sl(j, a, b, n):
    return slice(max(0, j + a), min(n, j + b))


def _win_mean(arr, j, a, b):
    n = len(arr)
    seg = arr[_sl(j, a, b, n)]
    if seg.size == 0:
        return np.nan
    return _nanstat(seg, "mean")


def _win_med(arr, j, a, b):
    seg = arr[_sl(j, a, b, len(arr))]
    return _nanstat(seg, "med") if seg.size else np.nan


def _win_q25(arr, j, a, b):
    seg = arr[_sl(j, a, b, len(arr))]
    return _nanstat(seg, "q25") if seg.size else np.nan


def _pos(a):
    a = np.asarray(a, dtype=np.float64)
    if not np.isfinite(a).any():
        return np.nan
    return float(np.nanmax(a))


def _log_series(a, floor=1e-6):
    return np.log(np.maximum(np.asarray(a, dtype=np.float64), floor))


def _ratio(a, b, eps=1e-6):
    return float((a + eps) / (b + eps))


def clamp_anchor(j, n=1024):
    j = int(j)
    if j < MIN_ONSET:
        j = MIN_ONSET
    if j > MAX_ANCHOR:
        j = MAX_ANCHOR
    if j > n - 1:
        j = n - 1
    return j


H_NAMES = (
    "a_max", "a_l2", "a_topk", "a_mass", "a_smax", "a_nmin", "a_nmass", "a_asym_l2", "a_q99",
    "lv_rough", "lv_grad", "lv_curv", "lv_grad_r", "lv_curv_r", "lv_ptp",
    "ac_fix_1", "ac_fix_r10", "ac_fix_r20", "ac_fix_max",
    "zh_zt_max", "zh_zt_top2", "zh_zt_max_pv", "zh_zt_max_du0", "zh_zt_G", "zh_zsp_max",
)


def extract_h(h, j):
    """Anchor-aligned stats of causal expert channels (raw abrupt + ghost novelty).

    h: dict name -> per-line array (1024,) for the names in H_NAMES.
    Returns dict of features: per channel value at j, max/mean over j..j+3,
    premax over [j-96, j), delta and ratio, plus ratio-derived combinations.
    """
    n = len(next(iter(h.values())))
    j = clamp_anchor(j, n)
    sl3 = slice(j, min(n, j + 4))
    slp = slice(max(0, j - 96), j)
    f = {}
    v = {}
    eps = 0.05
    for nm in H_NAMES:
        if nm not in h:
            continue
        a = np.asarray(h[nm], dtype=np.float64)
        aj = float(a[j])
        sl = a[sl3]
        a3 = float(np.nanmax(sl)) if sl.size else np.nan
        a3m = float(np.nanmean(sl)) if sl.size else np.nan
        pre = a[slp]
        p3 = float(np.nanmax(pre)) if pre.size else np.nan
        f[f"h_{nm}_j"] = aj
        f[f"h_{nm}_max3"] = a3
        f[f"h_{nm}_mean3"] = a3m
        f[f"h_{nm}_premax"] = p3
        f[f"h_{nm}_delta3"] = a3 - p3
        f[f"h_{nm}_ratio3"] = (a3 + eps) / (p3 + eps)
        v[nm] = (aj, a3, a3m, p3)
    def G(nm, k):
        return f.get(f"h_{nm}_{k}", np.nan)
    f["h_conc_l2_mass3"] = G("a_l2", "max3") / (G("a_mass", "max3") + 1e-4)
    f["h_peak_over_mass3"] = G("a_max", "max3") / (G("a_mass", "max3") + 1e-4)
    f["h_topk_over_mass3"] = G("a_topk", "max3") / (G("a_mass", "max3") + 1e-4)
    f["h_smax_over_l2_3"] = G("a_smax", "max3") / (G("a_l2", "max3") + 1e-4)
    f["h_topk_over_l2_3"] = G("a_topk", "max3") / (G("a_l2", "max3") + 1e-4)
    f["h_neg_pos_peak3"] = G("a_nmin", "max3") / (abs(G("a_max", "max3")) + 1e-6)
    f["h_neg_pos_j"] = G("a_nmin", "j") / (abs(G("a_max", "j")) + 1e-6)
    f["h_ghost_over_abrupt3"] = G("zh_zt_max", "max3") / (G("a_l2", "max3") + 0.1)
    f["h_ghost_over_abrupt_j"] = G("zh_zt_max", "j") / (G("a_l2", "j") + 0.1)
    f["h_ghost_pv_share3"] = G("zh_zt_max_pv", "max3") / (abs(G("zh_zt_max", "max3")) + 3.0)
    f["h_ghost_du_share3"] = G("zh_zt_max_du0", "max3") / (abs(G("zh_zt_max", "max3")) + 3.0)
    f["h_ac_over_rough3"] = G("ac_fix_max", "max3") / (G("lv_rough", "max3") + 1e-3)
    f["h_gradr_delta3"] = G("lv_grad_r", "max3") - G("lv_grad_r", "premax")
    f["h_curvr_delta3"] = G("lv_curv_r", "max3") - G("lv_curv_r", "premax")
    f["h_rough_delta3"] = G("lv_rough", "max3") - G("lv_rough", "premax")
    return f


def extract(d, j, pitch, meta):
    """Return (names, values) for anchor j.

    d keys (all 1024-length unless noted):
      lr, levels (1024,12), sigma, sharp, trdiff, zstd,
      raw (1024, N_RAW) as produced by online_raw.RawRowFeatures,
      fs_p, fs_raw, fs_lpPg_z, fs_lpNg_z, fs_lpPdg_z, fs_lpPg_avg, fs_lpNg_avg, fs_lpPdg_avg,
      s_abrupt, s_diff, s_mass, v_diff, v_mass, pv6, pfused
    meta: dict with pitch, untriggered (bool), tau_v6, tau_fast, w_fast, raw_names
    """
    n = len(d["lr"])
    j = clamp_anchor(j, n)
    f = {}
    raw_names = list(meta.get("raw_names", []))
    raw = d.get("raw")
    raw_col = {nm: raw[:, i] for i, nm in enumerate(raw_names)} if raw is not None else {}

    tau_v6 = float(meta["tau_v6"])
    tau_fast = float(meta["tau_fast"])
    w_fast = float(meta["w_fast"])
    pv6 = d.get("pv6")
    pfast = d.get("fs_p")
    pfused = d.get("pfused")

    # ---------------- Group A: anchor / module evidence ----------------
    sl3 = slice(j, min(n, j + 4))
    has_fs = "fs_raw" in d
    f["a_y_frac"] = j / 1024.0
    f["a_pitch"] = float(pitch)
    f["a_untriggered"] = 1.0 if meta.get("untriggered", False) else 0.0
    f["a_trig_p_v6"] = float(pv6[j]) if pv6 is not None else np.nan
    f["a_trig_p_fast"] = float(pfast[j]) if pfast is not None else np.nan
    f["a_trig_e_v6"] = f["a_trig_p_v6"] / tau_v6
    f["a_trig_e_fast"] = f["a_trig_p_fast"] / tau_fast
    f["a_trig_e_ratio"] = _ratio(f["a_trig_e_fast"], f["a_trig_e_v6"])
    f["a_trig_fused"] = float(pfused[j]) if pfused is not None else np.nan
    if has_fs:
        fs_raw = d["fs_raw"]
        pre_raw = fs_raw[max(0, j - 96):j]
        fast_raw_premax = float(pre_raw.max()) if pre_raw.size else 0.0
        fast_raw_max3 = float(fs_raw[sl3].max()) if fs_raw[sl3].size else 0.0
        fast_raw_j = float(fs_raw[j])
        s1 = max(float(d["fs_lpPg_avg"][j]) - 1.5 * float(d["fs_lpNg_avg"][j]), 0.0)
        s0 = max(float(d["fs_lpPg_z"][j]) - 2.0 * float(d["fs_lpNg_z"][j]), 0.0)
        f["a_fast_raw_j"] = fast_raw_j
        f["a_fast_raw_max3"] = fast_raw_max3
        f["a_fast_raw_premax"] = fast_raw_premax
        f["a_fast_raw_ratio_j"] = _ratio(fast_raw_j, fast_raw_premax)
        f["a_fast_raw_ratio_max3"] = _ratio(fast_raw_max3, fast_raw_premax)
        f["a_fast_s1_j"] = s1
        f["a_fast_s0_j"] = s0
    else:
        for k in ("a_fast_raw_j", "a_fast_raw_max3", "a_fast_raw_premax", "a_fast_raw_ratio_j",
                  "a_fast_raw_ratio_max3", "a_fast_s1_j", "a_fast_s0_j"):
            f[k] = np.nan

    # ---------------- Group B: apparent log-radius curve ----------------
    lr = np.asarray(d["lr"], float)
    bse = lr[:min(103, n)]
    bfin = bse[np.isfinite(bse)]
    if bfin.size >= 5:
        b_med = float(np.median(bfin))
        b_q25 = float(np.quantile(bfin, 0.25))
        b_q75 = float(np.quantile(bfin, 0.75))
        b_q90 = float(np.quantile(bfin, 0.90))
        b_mad = float(np.median(np.abs(bfin - b_med))) + 1e-3
    else:
        b_med = b_q25 = b_q75 = b_q90 = b_mad = np.nan
    pre = lr[_sl(j, *W_PRE, n)]
    pre_med = _nanstat(pre, "med"); pre_q25 = _nanstat(pre, "q25")
    pre_fin = float(np.isfinite(pre).mean()) if pre.size else np.nan
    f["b_med"] = b_med
    f["b_mad"] = b_mad
    f["b_pre_med_delta"] = pre_med - b_med
    f["b_pre_q25_delta"] = pre_q25 - b_q25
    wm, wq = [], []
    for (a, b), nm in zip(WINS, WIN_NAMES):
        seg = lr[_sl(j, a, b, n)]
        med = _nanstat(seg, "med"); q25 = _nanstat(seg, "q25")
        wm.append(med); wq.append(q25)
        f[f"b_{nm}_med_delta"] = med - b_med
        f[f"b_{nm}_q25_delta"] = q25 - b_q25
        f[f"b_{nm}_fin"] = float(np.isfinite(seg).mean()) if seg.size else np.nan
    f["b_w2_minus_w1"] = wm[1] - wm[0]
    f["b_w3_minus_w1"] = wm[2] - wm[0]
    f["b_w4_minus_w1"] = wm[3] - wm[0]
    f["b_w4_minus_w3"] = wm[3] - wm[2]
    f["b_jump_vs_growth"] = wm[0] - wm[2]
    f["b_q25_w3_minus_w1"] = wq[2] - wq[0]
    seg = lr[j:min(n, j + 128)]
    idx = np.flatnonzero(np.isfinite(seg))
    if len(idx) >= 8:
        f["b_slope128"] = float(np.polyfit(idx / 128.0, seg[idx], 1)[0])
    else:
        f["b_slope128"] = np.nan
    end = lr[max(0, n - 96):]
    f["b_end96_med_delta"] = _nanstat(end, "med") - b_med
    f["b_end96_q25_delta"] = _nanstat(end, "q25") - b_q25
    f["b_mid_med_delta"] = _win_med(lr, n, -480, -160) - b_med

    # ---------------- Group C: 12 residual rung levels ----------------
    levels = np.asarray(d["levels"], float)
    sigma = np.asarray(d["sigma"], float)
    thr = np.maximum(5.0 * sigma, 0.25)
    rlv = levels / thr[:, None]
    base = rlv[:min(103, n)]
    pre_l = rlv[_sl(j, *W_PRE, n)]
    base_mean = np.nanmean(base, axis=0) if base.size else np.full(12, np.nan)
    pre_mean = np.nanmean(pre_l, axis=0) if pre_l.size else np.full(12, np.nan)
    win_means = {}
    for (a, b), nm in zip(WINS, WIN_NAMES):
        seg = rlv[_sl(j, a, b, n)]
        win_means[nm] = np.nanmean(seg, axis=0) if seg.size else np.full(12, np.nan)
    for i in range(12):
        f[f"c_rung{i}_w1_base"] = win_means["w1"][i] - base_mean[i]
        f[f"c_rung{i}_w2_base"] = win_means["w2"][i] - base_mean[i]
        f[f"c_rung{i}_w3_base"] = win_means["w3"][i] - base_mean[i]
        f[f"c_rung{i}_pre_base"] = pre_mean[i] - base_mean[i]
    rung_cnt = np.isfinite(rlv).sum(axis=1)
    cnt_pre = _win_mean(rung_cnt, j, *W_PRE)
    f["c_rungcnt_pre"] = cnt_pre
    for (a, b), nm in zip(WINS, WIN_NAMES):
        f[f"c_rungcnt_{nm}"] = _win_mean(rung_cnt, j, a, b)
        f[f"c_rungcnt_{nm}_delta"] = _win_mean(rung_cnt, j, a, b) - cnt_pre
    hi = slice(8, 12)
    lo = slice(0, 4)
    for nm in ("w1", "w2", "w3"):
        w = win_means[nm]
        f[f"c_rung_hi_{nm}"] = float(np.nanmean(w[hi] - base_mean[hi]))
        f[f"c_rung_lo_{nm}"] = float(np.nanmean(w[lo] - base_mean[lo]))
        f[f"c_rung_hi_lo_{nm}"] = f[f"c_rung_hi_{nm}"] - f[f"c_rung_lo_{nm}"]
    f["c_rung_hi_minus_w1w3"] = f["c_rung_hi_w3"] - f["c_rung_hi_w1"]

    # ---------------- Group D: shape / noise signals ----------------
    shape_sigs = {
        "sharp": _log_series(d["sharp"]),
        "zstd": _log_series(d["zstd"]),
        "trdiff": _log_series(d["trdiff"]),
        "hp_rms": _log_series(raw_col["hp_rms"]) if "hp_rms" in raw_col else None,
        "hp_absmax": _log_series(raw_col["hp_absmax"]) if "hp_absmax" in raw_col else None,
        "grad_rms": _log_series(raw_col["grad_rms"]) if "grad_rms" in raw_col else None,
        "grad_absmax": _log_series(raw_col["grad_absmax"]) if "grad_absmax" in raw_col else None,
    }
    for nm, s in shape_sigs.items():
        if s is None:
            continue
        f[f"d_{nm}_pre"] = _win_mean(s, j, *W_PRE)
        for (a, b), wn in zip(WINS, WIN_NAMES):
            f[f"d_{nm}_{wn}"] = _win_mean(s, j, a, b) - f[f"d_{nm}_pre"]

    # ---------------- Group E: row-difference / asymmetry signals ----------------
    rd_sigs = ["rd_pos_mass", "rd_pos_l2", "rd_pos_max", "rd_neg_mass", "rd_neg_l2", "rd_neg_max",
               "rd_asym", "grad_asym"]
    for nm in rd_sigs:
        if nm not in raw_col:
            continue
        s = raw_col[nm]
        pre_m = _win_mean(s, j, *W_PRE)
        pre_mx = _pos(s[_sl(j, *W_PRE, n)])
        f[f"e_{nm}_pre"] = pre_m
        for (a, b), wn in zip(WINS, WIN_NAMES):
            f[f"e_{nm}_{wn}"] = _win_mean(s, j, a, b) - pre_m
        f[f"e_{nm}_j"] = float(s[j])
        f[f"e_{nm}_max3"] = float(s[sl3].max()) if s[sl3].size else np.nan
        f[f"e_{nm}_ratio3"] = _ratio(f[f"e_{nm}_max3"], pre_mx)
    for nm in ("rd_npos", "rd_nneg"):
        if nm not in raw_col:
            continue
        s = raw_col[nm]
        pre_m = _win_mean(s, j, *W_PRE)
        pre_mx = _pos(s[_sl(j, *W_PRE, n)])
        f[f"e_{nm}_pre"] = pre_m
        f[f"e_{nm}_w1"] = _win_mean(s, j, 0, 16) - pre_m
        f[f"e_{nm}_w3"] = _win_mean(s, j, 64, 160) - pre_m
        f[f"e_{nm}_max3"] = float(s[sl3].max()) if s[sl3].size else np.nan
        f[f"e_{nm}_ratio3"] = _ratio(f[f"e_{nm}_max3"], pre_mx)

    # ---------------- Group F: flatness, autocorrelation / ghost ----------------
    flat_sigs = ["high3_frac", "z_range", "flat_frac", "acf_b1", "acf_b2", "acf_b3", "acf_b4",
                 "acf_max", "acf_lag_nm"]
    for nm in flat_sigs:
        if nm not in raw_col:
            continue
        s = raw_col[nm]
        pre_m = _win_mean(s, j, *W_PRE)
        f[f"f_{nm}_pre"] = pre_m
        for (a, b), wn in zip(WINS, WIN_NAMES):
            f[f"f_{nm}_{wn}"] = _win_mean(s, j, a, b) - pre_m
        if nm in ("acf_max", "acf_b1", "acf_b2", "high3_frac", "z_range", "flat_frac"):
            pre_mx = _pos(s[_sl(j, *W_PRE, n)])
            f[f"f_{nm}_j"] = float(s[j])
            f[f"f_{nm}_max3"] = float(s[sl3].max()) if s[sl3].size else np.nan
            f[f"f_{nm}_ratio3"] = _ratio(f[f"f_{nm}_max3"], pre_mx)

    # ---------------- Group G: abrupt / faststep channel features ----------------
    for nm in ("s_abrupt", "s_diff", "s_mass", "v_diff", "v_mass"):
        if nm not in d:
            continue
        s = np.asarray(d[nm], float)
        pre_mx = _pos(s[_sl(j, -200, 0, n)])
        f[f"g_{nm}_j"] = float(s[j])
        f[f"g_{nm}_max3"] = float(s[sl3].max()) if s[sl3].size else np.nan
        f[f"g_{nm}_premax"] = pre_mx
        f[f"g_{nm}_ratio3"] = _ratio(f[f"g_{nm}_max3"], pre_mx)
    for nm in ("fs_lpPg_z", "fs_lpNg_z", "fs_lpPd_z", "fs_lpPg_avg", "fs_lpNg_avg", "fs_lpPd_avg"):
        if nm not in d:
            continue
        s = np.asarray(d[nm], float)
        f[f"g_{nm}_j"] = float(s[j])
        f[f"g_{nm}_max3"] = float(s[sl3].max()) if s[sl3].size else np.nan
        f[f"g_{nm}_premax"] = _pos(s[_sl(j, -200, 0, n)])

    if d.get("h_arrays") is not None:
        f.update(extract_h(d["h_arrays"], j))

    names = list(f.keys())
    vals = np.array([f[k] for k in names], dtype=np.float64)
    return names, vals


# --------------------------------------------------------------------------- #
# v6 anchor-aligned features (used only by the frozen synthetic-trained v6
# classifier in the ensemble; NumPy/SciPy-only copy of the v6 stream_features.cls_features)
# --------------------------------------------------------------------------- #
V6_CLS_NAMES = ['b_med', 'b_fin', 'pitch', 'w1_rise_mean', 'w1_rise_q25', 'w1_rise_med', 'w1_fin', 'w2_rise_mean', 'w2_rise_q25', 'w2_rise_med', 'w2_fin', 'w3_rise_mean', 'w3_rise_q25', 'w3_rise_med', 'w3_fin', 'w4_rise_mean', 'w4_rise_q25', 'w4_rise_med', 'w4_fin', 'w5_rise_mean', 'w5_rise_q25', 'w5_rise_med', 'w5_fin', 'jump_vs_growth', 'growth_w3_w1', 'end_rise_med', 'end_rise_q25', 'rise_norm_w2', 'pre_med_minus_base', 'slope128', 'lev_d_0', 'lev_post_0', 'lev_d_1', 'lev_post_1', 'lev_d_2', 'lev_post_2', 'lev_d_3', 'lev_post_3', 'lev_d_4', 'lev_post_4', 'lev_d_5', 'lev_post_5', 'lev_d_6', 'lev_post_6', 'lev_d_7', 'lev_post_7', 'lev_d_8', 'lev_post_8', 'lev_d_9', 'lev_post_9', 'lev_d_10', 'lev_post_10', 'lev_d_11', 'lev_post_11', 'sharp_d_base', 'sharp_d_pre', 'trdiff_d_base', 'trdiff_d_pre', 'zstd_d_base', 'zstd_d_pre', 'sigma_d_base', 'sigma_d_pre', 'ystar_frac']

_V6_M = 103
_V6_LVL = 12


def _v6_nanq(a, q):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return float(np.quantile(a, q)) if len(a) >= 3 else np.nan


def _v6_nanmean(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else np.nan


def v6_cls_features(d, ystar, pitch):
    n = len(d["lr"])
    lr = d["lr"].astype(float); levels = d["levels"].astype(float)
    sharp = np.log(np.maximum(d["sharp"].astype(float), 1e-6))
    trdiff = np.log(np.maximum(d["trdiff"].astype(float), 1e-6))
    zstd = np.log(np.maximum(d["zstd"].astype(float), 1e-6))
    sigma = np.log(np.maximum(d["sigma"].astype(float), 1e-6))
    out = {}
    B = slice(0, min(_V6_M, n))
    b_med = _v6_nanq(lr[B], 0.5); b_q25 = _v6_nanq(lr[B], 0.25); b_q90 = _v6_nanq(lr[B], 0.9)
    b_mad = _v6_nanq(np.abs(lr[B] - b_med), 0.5)
    b_mad = b_mad if np.isfinite(b_mad) else 0.2
    out["b_med"] = b_med; out["b_fin"] = float(np.isfinite(lr[B]).mean()); out["pitch"] = float(pitch)
    ystar = int(ystar)
    if ystar < 0:
        ystar = 512
    pre_lo = max(0, ystar - 96)
    pre = slice(pre_lo, ystar)
    wins = [("w1", 0, 16), ("w2", 16, 64), ("w3", 64, 160), ("w4", 160, 400), ("w5", 400, 1024)]
    for nm, a, b in wins:
        sl = slice(min(n, ystar + a), min(n, ystar + b))
        if sl.start >= n or sl.stop - sl.start < 4:
            out[f"{nm}_rise_mean"] = np.nan; out[f"{nm}_rise_q25"] = np.nan
            out[f"{nm}_rise_med"] = np.nan; out[f"{nm}_fin"] = np.nan
            continue
        seg = lr[sl]
        out[f"{nm}_rise_mean"] = _v6_nanmean(seg) - b_med
        out[f"{nm}_rise_q25"] = _v6_nanq(seg, 0.25) - b_q25
        out[f"{nm}_rise_med"] = _v6_nanq(seg, 0.5) - b_med
        out[f"{nm}_fin"] = float(np.isfinite(seg).mean())
    out["jump_vs_growth"] = out.get("w1_rise_mean", np.nan) - out.get("w3_rise_mean", np.nan)
    out["growth_w3_w1"] = out.get("w3_rise_mean", np.nan) - out.get("w1_rise_mean", np.nan)
    out["end_rise_med"] = _v6_nanq(lr[max(0, n - 96):], 0.5) - b_med
    out["end_rise_q25"] = _v6_nanq(lr[max(0, n - 96):], 0.25) - b_q25
    out["rise_norm_w2"] = (_v6_nanmean(lr[min(n, ystar + 16):min(n, ystar + 64)]) - b_med) / b_mad if b_mad > 0 else np.nan
    out["pre_med_minus_base"] = _v6_nanq(lr[pre], 0.5) - b_med
    seg = lr[ystar:min(n, ystar + 128)]
    idx = np.flatnonzero(np.isfinite(seg))
    if len(idx) >= 8:
        x = idx / 128.0; yv = seg[idx]
        out["slope128"] = float(np.polyfit(x, yv, 1)[0])
    else:
        out["slope128"] = np.nan
    lr_pre_base = levels[B]; lr_post = levels[min(n, ystar + 16):]
    for i in range(_V6_LVL):
        a = _v6_nanmean(lr_post[:, i]); b = _v6_nanmean(lr_pre_base[:, i])
        out[f"lev_d_{i}"] = a - b
        out[f"lev_post_{i}"] = a
    for nm, arr in (("sharp", sharp), ("trdiff", trdiff), ("zstd", zstd), ("sigma", sigma)):
        post = slice(min(n, ystar + 16), n)
        out[f"{nm}_d_base"] = _v6_nanmean(arr[post]) - _v6_nanmean(arr[B])
        out[f"{nm}_d_pre"] = _v6_nanmean(arr[post]) - _v6_nanmean(arr[pre])
    out["ystar_frac"] = ystar / 1024.0
    return out
