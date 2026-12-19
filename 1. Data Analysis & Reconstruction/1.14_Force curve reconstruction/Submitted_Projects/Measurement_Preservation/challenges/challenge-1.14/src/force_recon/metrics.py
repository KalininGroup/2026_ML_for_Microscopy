"""Curve reconstruction errors and curve-derived physical measurements (force in nN)."""
from __future__ import annotations

import numpy as np


def physical_measurements(force_nN: np.ndarray, turn_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (peak repulsive force, adhesion magnitude), both in nN, per curve.

    peak force: maximum force on approach up to and including the closest-approach sample
                (samples 0..turn_index inclusive).
    adhesion:   magnitude of the minimum (pull-off) force on the retract branch
                (samples turn_index..end): -min(force), reported as a positive magnitude.
    Both definitions are applied identically to original and reconstructed curves.
    """
    f = np.asarray(force_nN, dtype=np.float64)
    turn = int(turn_index)
    peak = f[:, : turn + 1].max(axis=1)
    adhesion = -f[:, turn:].min(axis=1)
    return peak, adhesion


def curve_errors(pred: np.ndarray, orig: np.ndarray, turn_index: int) -> dict:
    """Per-curve reconstruction and measurement error arrays."""
    err = pred - orig
    rmse = np.sqrt(np.mean(err * err, axis=1))
    mae = np.mean(np.abs(err), axis=1)
    ptp = np.ptp(orig, axis=1)
    nrmse_pct = 100.0 * rmse / np.maximum(ptp, 1e-12)
    ss_res = np.sum(err * err, axis=1)
    ss_tot = np.sum((orig - orig.mean(axis=1, keepdims=True)) ** 2, axis=1)
    r2 = 1.0 - ss_res / np.maximum(ss_tot, 1e-12)
    max_abs = np.max(np.abs(err), axis=1)
    op, oa = physical_measurements(orig, turn_index)
    pp, pa = physical_measurements(pred, turn_index)
    peak_err = pp - op
    adh_err = pa - oa
    return {
        "rmse": rmse, "mae": mae, "nrmse_pct": nrmse_pct, "r2": r2, "max_abs": max_abs,
        "orig_peak": op, "pred_peak": pp, "peak_abs_err": np.abs(peak_err), "peak_err": peak_err,
        "peak_rel_pct": 100.0 * np.abs(peak_err) / np.maximum(np.abs(op), 1e-12),
        "orig_adh": oa, "pred_adh": pa, "adh_abs_err": np.abs(adh_err), "adh_err": adh_err,
        "adh_rel_pct": 100.0 * np.abs(adh_err) / np.maximum(np.abs(oa), 1e-12),
    }


def pooled_summary(store: dict, n: int) -> dict:
    """Convert accumulated sums (from evaluator) into pooled mean/std/correlation metrics."""
    def mean(k: str) -> float:
        return float(store.get(k, 0.0) / max(n, 1))

    def std(k: str, mean_val: float) -> float:
        var = store.get(k + "_sq", 0.0) / max(n, 1) - mean_val ** 2
        return float(np.sqrt(max(var, 0.0)))

    out = {}
    for key, name in [("rmse", "rmse"), ("mae", "mae"), ("nrmse_pct", "nrmse_pct"), ("r2", "r2"),
                      ("max_abs", "max_abs"), ("peak_abs_err", "peak_mae"), ("peak_rel_pct", "peak_mae_pct"),
                      ("adh_abs_err", "adh_mae"), ("adh_rel_pct", "adh_mae_pct"),
                      ("orig_peak", "orig_peak_mean"), ("pred_peak", "pred_peak_mean"),
                      ("orig_adh", "orig_adh_mean"), ("pred_adh", "pred_adh_mean")]:
        mval = mean(key)
        out[name + "_mean"] = mval
        out[name + "_sd"] = std(key, mval)
    out["rmse_median_proxy"] = out["rmse_mean"]
    # RMSE of measurement errors and bias
    for base, tag in [("peak_err", "peak"), ("adh_err", "adh")]:
        bias = mean(base)
        rmse_m = float(np.sqrt(max(store.get(base + "_sq", 0.0) / max(n, 1), 0.0)))
        out[f"{tag}_bias_mean"] = bias
        out[f"{tag}_rmse"] = rmse_m
        # correlation between original and reconstructed measurement
        so = store.get("orig_" + tag, 0.0); sp = store.get("pred_" + tag, 0.0)
        soo = store.get("orig_" + tag + "_sq", 0.0); spp = store.get("pred_" + tag + "_sq", 0.0)
        sop = store.get("orig_" + tag + "_x_pred", 0.0)
        var_o = soo - so * so / max(n, 1); var_p = spp - sp * sp / max(n, 1)
        cov = sop - so * sp / max(n, 1)
        out[f"{tag}_corr"] = float(cov / np.sqrt(var_o * var_p)) if var_o > 0 and var_p > 0 else float("nan")
        out[f"{tag}_mae_max"] = float(store.get(base + "_abs_max", 0.0))
    return out
