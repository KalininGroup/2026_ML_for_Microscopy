"""Tests for calibration and sub-score/score composition."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from afm_quality.scoring import (calibrate_from_features, combine_subscores,
                                 subscores_from_features)


def _toy_features(scale=1.0, n=9):
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        rows.append({
            "coh_mid_nm": scale * (0.08 + 0.005 * i + rng.uniform(0, 0.002)),
            "coh_coarse_nm": scale * (0.07 + 0.004 * i + rng.uniform(0, 0.002)),
            "genuine_detail_nm": 0.1 + 0.005 * i,
            "noise_sigma_nm": 0.08 + 0.002 * i + rng.uniform(0, 0.001),
            "row_offset_excess_nm": 0.010 + 0.001 * i + rng.uniform(0, 0.0005),
            "col_offset_excess_nm": 0.006 + 0.0005 * i,
            "ncc_mid": 0.60 + 0.02 * i,
            "ncc_coarse": 0.97, "ncc_full_detrended": 0.90,
            "Rq_T_nm": 0.3 + 0.02 * i, "snr_Rq": 4.0 + 0.2 * i, "lapvar_T_nm2": 0.04,
        })
    return pd.DataFrame(rows)


def test_calibration_uses_cohort_medians_and_anchor(cfg):
    df = _toy_features()
    cal = calibrate_from_features(df, cfg, files=["a.nhf"])
    assert cal["d50_mid_nm"] == pytest.approx(df["coh_mid_nm"].median())
    assert cal["d50_coarse_nm"] == pytest.approx(df["coh_coarse_nm"].median())
    assert cal["noise50_nm"] == pytest.approx(df["noise_sigma_nm"].median())
    assert cal["row50_nm"] == pytest.approx(df["row_offset_excess_nm"].median())
    assert cal["col50_nm"] == pytest.approx(df["col_offset_excess_nm"].median())
    assert cal["ncc50"] == pytest.approx(df["ncc_mid"].median())
    anchor = cfg["cohort_median_subscore"] / 100.0
    assert cal["p_ncc"] == pytest.approx(math.log(anchor) / math.log(df["ncc_mid"].median()))
    assert cal["cohort_median_subscore_anchor"] == cfg["cohort_median_subscore"]
    assert cal["n_scans"] == len(df)
    assert cal["spike_reference_fraction"] == cfg["spike_reference_fraction"]


def test_calibration_rejects_invalid_tables(cfg):
    df = _toy_features()
    df["ncc_mid"] = df["ncc_mid"] + 0.5  # median > 1, invalid for power-law calibration
    with pytest.raises(ValueError):
        calibrate_from_features(df, cfg)
    with pytest.raises(KeyError):
        calibrate_from_features(_toy_features().drop(columns=["coh_mid_nm"]), cfg)


def test_median_feature_vector_maps_to_anchor(cfg):
    df = _toy_features()
    cal = calibrate_from_features(df, cfg)
    med_feat = {
        "coh_mid_nm": float(df["coh_mid_nm"].median()),
        "coh_coarse_nm": float(df["coh_coarse_nm"].median()),
        "noise_sigma_nm": float(df["noise_sigma_nm"].median()),
        "row_offset_excess_nm": float(df["row_offset_excess_nm"].median()),
        "col_offset_excess_nm": float(df["col_offset_excess_nm"].median()),
        "spike_fraction": 0.0,
        "ncc_mid": float(df["ncc_mid"].median()),
    }
    subs = subscores_from_features(med_feat, cal, cfg)
    a = cfg["cohort_median_subscore"]
    for k, v in subs.items():
        assert v == pytest.approx(a, abs=0.5), (k, v)  # geometric detail combination of two anchored scales
    assert combine_subscores({"detail": a, "noise": a, "line": a, "consistency": a}, cfg) == pytest.approx(a)


def test_subscore_monotonicity(cfg):
    df = _toy_features()
    cal = calibrate_from_features(df, cfg)
    base = {
        "coh_mid_nm": 0.11, "coh_coarse_nm": 0.10, "noise_sigma_nm": 0.09,
        "row_offset_excess_nm": 0.014, "col_offset_excess_nm": 0.008,
        "spike_fraction": 0.0, "ncc_mid": 0.74,
    }
    s0 = subscores_from_features(base, cal, cfg)
    # detail rises with coherent detail in either band
    s_more_mid = subscores_from_features({**base, "coh_mid_nm": 0.16}, cal, cfg)
    s_more_coarse = subscores_from_features({**base, "coh_coarse_nm": 0.15}, cal, cfg)
    assert s_more_mid["detail"] > s0["detail"] and s_more_coarse["detail"] > s0["detail"]
    s_less_mid = subscores_from_features({**base, "coh_mid_nm": 0.05}, cal, cfg)
    assert s_less_mid["detail"] < s0["detail"]
    # zero detail approaches the floor
    s_zero = subscores_from_features({**base, "coh_mid_nm": 0.0, "coh_coarse_nm": 0.0}, cal, cfg)
    assert s_zero["detail"] <= 1.0
    # noise sub-score decreases with noise
    s_noisy = subscores_from_features({**base, "noise_sigma_nm": 0.25}, cal, cfg)
    assert s_noisy["noise"] < s0["noise"]
    # line sub-score decreases with row offsets, column offsets and spikes
    assert subscores_from_features({**base, "row_offset_excess_nm": 0.05}, cal, cfg)["line"] < s0["line"]
    assert subscores_from_features({**base, "col_offset_excess_nm": 0.03}, cal, cfg)["line"] < s0["line"]
    assert subscores_from_features({**base, "spike_fraction": 0.001}, cal, cfg)["line"] < s0["line"]
    # consistency increases with NCC
    s_better = subscores_from_features({**base, "ncc_mid": 0.95}, cal, cfg)
    s_worse = subscores_from_features({**base, "ncc_mid": 0.30}, cal, cfg)
    assert s_better["consistency"] > s0["consistency"] > s_worse["consistency"]
    assert s_worse["consistency"] > 0.0


def test_geometric_mean_requires_every_pillar(cfg):
    all_high = {"detail": 100.0, "noise": 100.0, "line": 100.0, "consistency": 100.0}
    assert combine_subscores(all_high, cfg) == pytest.approx(100.0)
    no_detail = {"detail": cfg["subscore_floor"], "noise": 100.0, "line": 100.0, "consistency": 100.0}
    q = combine_subscores(no_detail, cfg)
    w_d = cfg["weights"]["detail"]
    assert q == pytest.approx(100.0 * (cfg["subscore_floor"] / 100.0) ** w_d)
    assert q < 10.0  # missing detail cannot be compensated by perfect other pillars


def test_weights_and_validation(cfg):
    assert sum(cfg["weights"].values()) == pytest.approx(1.0)
    assert sum(cfg["detail_scale_weights"].values()) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        combine_subscores({"detail": 50, "noise": 50, "line": 50, "consistency": 50},
                          {**cfg, "weights": {"detail": 0.5, "noise": 0.5, "line": 0.5, "consistency": 0.5}})
    with pytest.raises(ValueError):
        subscores_from_features(
            {"coh_mid_nm": 0.1, "coh_coarse_nm": 0.1, "noise_sigma_nm": 0.1, "row_offset_excess_nm": 0.01,
             "col_offset_excess_nm": 0.01, "spike_fraction": 0.0, "ncc_mid": 0.7},
            {"d50_mid_nm": 0.1, "d50_coarse_nm": 0.1, "noise50_nm": 0.1, "row50_nm": 0.01,
             "col50_nm": 0.01, "ncc50": 0.7, "p_ncc": 1.0},
            {**cfg, "detail_scale_weights": {"mid": 0.5, "coarse": 0.7}})
