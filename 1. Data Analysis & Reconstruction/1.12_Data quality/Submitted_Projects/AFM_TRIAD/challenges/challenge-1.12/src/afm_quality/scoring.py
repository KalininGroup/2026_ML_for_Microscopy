"""Sub-score calibration and combination (0-100 quality score).

Every reference constant is a *median of the 40 real experimental scans*
(``configs/calibration.json``); no quality labels, no synthetic corruptions and
no fitted regression weights are used.  Each scale-specific sub-score is mapped
so that a scan whose feature equals the cohort median receives the anchor value
``a = 75`` (``configs/scoring.json: cohort_median_subscore``), with 0 as the
worst possible score and 100 as the ideal:

* Detail        scale sub-scores ``D_k = 100 * (1 - (1-a)^(coh_k / c50_k))``
                for ``k in {mid, coarse}``, combined geometrically
                ``D = 100 * (D_mid/100)^0.8 * (D_coarse/100)^0.2``
                (a missing fine band drives D down even if coarse banding
                survives; ``D_k = 0`` at zero coherent detail)
* Noise         ``N = 100 * nref^2 / (nref^2 + sigma^2)``, ``nref = n50*sqrt(a/(1-a))``
* Line/Artifact ``L = 100 / (1 + ((1-a)/a) * odds)``,
                 ``odds = w_row*(row/row50)^2 + w_col*(col/col50)^2 + (spike/spike_ref)^2``
* Consistency   ``C = 100 * clip(ncc, 0, 1)^p``, ``p = ln(a)/ln(ncc50)``

Total score: weighted geometric mean of the four sub-scores,

    Q = 100 * prod_i (S_i/100)^w_i,   sum_i w_i = 1,
    w = (detail 0.40, noise 0.20, line 0.15, consistency 0.25).

The geometric mean expresses a *necessity* requirement: an image with excellent
reproducibility but no genuine detail (over-smoothed) cannot compensate with
other pillars, and an image with abundant detail but heavy noise or severe line
artifacts is penalised in proportion.
"""
from __future__ import annotations

import datetime as _dt
import math
from typing import Any

import numpy as np
import pandas as pd

SUBSCORE_NAMES = ("detail", "noise", "line", "consistency")
DETAIL_SCALES = ("mid", "coarse")


def calibrate_from_features(feature_df: pd.DataFrame, scoring_cfg: dict[str, Any],
                            files: list[str] | None = None) -> dict[str, Any]:
    """Derive cohort-median reference constants from a real-scan feature table.

    Parameters
    ----------
    feature_df : DataFrame with the engine's feature columns for the clean
        experimental scans (one row per image).
    """
    need = ["coh_mid_nm", "coh_coarse_nm", "noise_sigma_nm", "row_offset_excess_nm",
            "col_offset_excess_nm", "ncc_mid"]
    missing = [c for c in need if c not in feature_df.columns]
    if missing:
        raise KeyError(f"feature table lacks columns {missing}")
    d50_mid = float(feature_df["coh_mid_nm"].median())
    d50_coarse = float(feature_df["coh_coarse_nm"].median())
    n50 = float(feature_df["noise_sigma_nm"].median())
    row50 = float(feature_df["row_offset_excess_nm"].median())
    col50 = float(feature_df["col_offset_excess_nm"].median())
    ncc50 = float(feature_df["ncc_mid"].median())
    if not (0.0 < ncc50 < 1.0):
        raise ValueError(f"cohort median ncc_mid={ncc50} must lie in (0,1) for power-law calibration")
    for name, val in (("d50_mid_nm", d50_mid), ("d50_coarse_nm", d50_coarse),
                      ("noise50_nm", n50), ("row50_nm", row50), ("col50_nm", col50)):
        if not (val > 0):
            raise ValueError(f"cohort median {name}={val} must be positive")
    anchor = float(scoring_cfg.get("cohort_median_subscore", 75.0))
    if not (0.0 < anchor < 100.0):
        raise ValueError("cohort_median_subscore must lie strictly between 0 and 100")
    a = anchor / 100.0
    p_ncc = float(math.log(a) / math.log(ncc50))
    q = {}
    for col in need + ["genuine_detail_nm", "ncc_coarse", "ncc_full_detrended",
                       "Rq_T_nm", "snr_Rq", "lapvar_T_nm2"]:
        if col in feature_df.columns:
            s = feature_df[col].astype(float)
            q[col] = {
                "min": float(s.min()), "p05": float(s.quantile(0.05)),
                "median": float(s.median()), "p95": float(s.quantile(0.95)),
                "max": float(s.max()),
            }
    cal = {
        "calibration_method": "median of 40 real experimental NHF scans; no labels, no synthetic data",
        "n_scans": int(len(feature_df)),
        "d50_mid_nm": d50_mid,
        "d50_coarse_nm": d50_coarse,
        "noise50_nm": n50,
        "row50_nm": row50,
        "col50_nm": col50,
        "ncc50": ncc50,
        "p_ncc": p_ncc,
        "cohort_median_subscore_anchor": anchor,
        "spike_reference_fraction": float(scoring_cfg["spike_reference_fraction"]),
        "cohort_feature_summary": q,
        "files": list(files) if files is not None else [],
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": ("Reference constants are cohort medians of the clean experimental scans. "
                 "They are frozen before corruption experiments are run."),
    }
    return cal


def subscores_from_features(features: dict[str, Any], calibration: dict[str, Any],
                            scoring_cfg: dict[str, Any]) -> dict[str, float]:
    """Map features to the four 0-100 sub-scores (higher = better)."""
    floor = float(scoring_cfg.get("subscore_floor", 1e-3))
    noise = float(features["noise_sigma_nm"])
    row = float(features["row_offset_excess_nm"])
    col = float(features["col_offset_excess_nm"])
    spike = float(features["spike_fraction"])
    ncc = float(features["ncc_mid"])

    n50 = float(calibration["noise50_nm"])
    row50 = float(calibration["row50_nm"])
    col50 = float(calibration["col50_nm"])
    p_ncc = float(calibration["p_ncc"])
    spike_ref = float(scoring_cfg["spike_reference_fraction"])
    lw = scoring_cfg["line_weights"]
    anchor = float(scoring_cfg.get("cohort_median_subscore", 75.0))
    a = anchor / 100.0
    one_minus_a = 1.0 - a
    nref = n50 * math.sqrt(a / (1.0 - a))
    odds_scale = (1.0 - a) / a

    # Detail / information: geometric combination of scale-specific saturating
    # sub-scores in reproducible coherent detail (mid 1-4 px, coarse 4-12 px).
    scale_w = scoring_cfg.get("detail_scale_weights", {"mid": 0.8, "coarse": 0.2})
    w_mid = float(scale_w["mid"])
    w_coarse = float(scale_w["coarse"])
    if not (abs(w_mid + w_coarse - 1.0) < 1e-9 and w_mid > 0 and w_coarse > 0):
        raise ValueError("detail_scale_weights must be positive and sum to 1.0")
    coh_mid = float(features["coh_mid_nm"])
    coh_coarse = float(features["coh_coarse_nm"])
    d_mid = 100.0 * (1.0 - one_minus_a ** (max(coh_mid, 0.0) / float(calibration["d50_mid_nm"])))
    d_coarse = 100.0 * (1.0 - one_minus_a ** (max(coh_coarse, 0.0) / float(calibration["d50_coarse_nm"])))
    d_mid_c = max(floor, min(100.0, d_mid))
    d_coarse_c = max(floor, min(100.0, d_coarse))
    s_detail = 100.0 * (d_mid_c / 100.0) ** w_mid * (d_coarse_c / 100.0) ** w_coarse

    # Noise: inverse-variance weighting relative to reference noise variance.
    s_noise = 100.0 * (nref ** 2) / (nref ** 2 + noise ** 2)

    # Line / artifact penalty: row offsets, fast-axis column offsets and spikes.
    odds = (float(lw["row"]) * (row / row50) ** 2
            + float(lw["col"]) * (col / col50) ** 2
            + (spike / spike_ref) ** 2)
    s_line = 100.0 / (1.0 + odds_scale * odds)

    # Trace-retrace consistency: power-law map of band-limited NCC.
    s_cons = 100.0 * max(0.0, min(1.0, ncc)) ** p_ncc

    out = {"detail": s_detail, "noise": s_noise, "line": s_line, "consistency": s_cons}
    return {k: float(max(floor, min(100.0, v))) for k, v in out.items()}


def combine_subscores(subscores: dict[str, float], scoring_cfg: dict[str, Any]) -> float:
    """Weighted geometric mean of the four sub-scores, on a 0-100 scale."""
    weights = scoring_cfg["weights"]
    wsum = float(sum(float(weights[k]) for k in SUBSCORE_NAMES))
    if abs(wsum - 1.0) > 1e-9:
        raise ValueError(f"sub-score weights must sum to 1.0, got {wsum}")
    floor = float(scoring_cfg.get("subscore_floor", 1e-3))
    logq = 0.0
    for k in SUBSCORE_NAMES:
        s = max(float(subscores[k]), floor)
        logq += float(weights[k]) * math.log(s / 100.0)
    return float(100.0 * math.exp(logq))
