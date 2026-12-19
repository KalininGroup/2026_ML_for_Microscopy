"""Configuration and calibration integrity tests."""
from __future__ import annotations

import json
import math
import pathlib

import pandas as pd
import pytest

from afm_quality import (DEFAULT_SCORING, PROJECT_ROOT, load_calibration, load_corruption_config,
                         load_scoring_config)
from afm_quality.baselines import BASELINES, METRIC_ORDER, baseline_table
from afm_quality.evaluation import CORRUPTION_ORDER, DIAGNOSTIC_CORRUPTIONS

CONFIG_DIR = PROJECT_ROOT / "configs"
RESULTS = PROJECT_ROOT / "results"


def test_scoring_json_mirrors_engine_defaults():
    on_disk = json.loads((CONFIG_DIR / "scoring.json").read_text(encoding="utf-8"))
    assert on_disk == DEFAULT_SCORING
    cfg = load_scoring_config()
    assert sum(cfg["weights"].values()) == pytest.approx(1.0)
    assert sum(cfg["detail_scale_weights"].values()) == pytest.approx(1.0)
    assert cfg["bands_px"]["mid"][0] < cfg["bands_px"]["mid"][1] <= cfg["bands_px"]["coarse"][1]
    assert cfg["trim_margin_px"] >= 0
    assert 0 < cfg["cohort_median_subscore"] < 100
    assert 0 < cfg["subscore_floor"] < 1
    assert cfg["spike_reference_fraction"] > 0 and cfg["spike_threshold_sigma"] > 0


def test_scoring_config_override_is_merged():
    cfg = load_scoring_config()
    p = CONFIG_DIR / "scoring.json"
    raw = json.loads(p.read_text(encoding="utf-8"))
    assert raw["weights"] == cfg["weights"]
    assert cfg["line_weights"]["row"] + cfg["line_weights"]["col"] == pytest.approx(1.0)


def test_corruption_config_structure():
    cc = load_corruption_config()
    assert int(cc["base_seed"]) > 0
    assert "seed_rule" in cc
    codes = []
    for fam in CORRUPTION_ORDER:
        assert fam in cc, fam
        spec = cc[fam]
        codes.append(int(spec["kind_code"]))
        levels = [float(x) for x in spec["levels"]]
        assert levels and all(x > 0 for x in levels), fam
        assert levels == sorted(levels) and len(set(levels)) == len(levels), fam
        assert isinstance(spec.get("fixed", {}), dict)
    assert len(set(codes)) == len(codes), "kind codes must be unique for deterministic seeds"
    assert cc["spikes_density"]["fixed"]["amplitude_rq"] > 0
    assert cc["spikes_amplitude"]["fixed"]["density"] > 0
    assert "shared_stripe" in DIAGNOSTIC_CORRUPTIONS
    assert "shared_stripe" in cc and cc["shared_stripe"].get("role", "").startswith("diagnostic")
    # required experimental coverage
    for fam in ("noise", "row_offsets", "row_gain", "spikes_density", "spikes_amplitude", "blur"):
        assert len(cc[fam]["levels"]) >= 4


def test_calibration_json_structure_and_anchor():
    cfg = load_scoring_config()
    cal = load_calibration()
    for k in ("d50_mid_nm", "d50_coarse_nm", "noise50_nm", "row50_nm", "col50_nm", "ncc50", "p_ncc"):
        assert k in cal and isinstance(cal[k], (int, float)) and math.isfinite(cal[k])
    assert 0 < cal["ncc50"] < 1
    assert cal["p_ncc"] == pytest.approx(math.log(cfg["cohort_median_subscore"] / 100.0) / math.log(cal["ncc50"]))
    assert cal["n_scans"] == 40
    assert cal["spike_reference_fraction"] == cfg["spike_reference_fraction"]
    assert cal["cohort_median_subscore_anchor"] == cfg["cohort_median_subscore"]
    assert "no labels" in cal["calibration_method"].lower()
    assert len(cal["files"]) == 40


def test_calibration_matches_real_cohort_medians_when_results_exist():
    f = RESULTS / "real_scores.csv"
    if not f.exists():
        pytest.skip("results/real_scores.csv not generated yet (run run.py --all)")
    df = pd.read_csv(f)
    cal = load_calibration()
    assert cal["d50_mid_nm"] == pytest.approx(df["coh_mid_nm"].median(), abs=1e-12)
    assert cal["d50_coarse_nm"] == pytest.approx(df["coh_coarse_nm"].median(), abs=1e-12)
    assert cal["noise50_nm"] == pytest.approx(df["noise_sigma_nm"].median(), abs=1e-12)
    assert cal["row50_nm"] == pytest.approx(df["row_offset_excess_nm"].median(), abs=1e-12)
    assert cal["col50_nm"] == pytest.approx(df["col_offset_excess_nm"].median(), abs=1e-12)
    assert cal["ncc50"] == pytest.approx(df["ncc_mid"].median(), abs=1e-12)


def test_baseline_registry_and_orientation():
    assert METRIC_ORDER[0] == "Proposed_Q"
    assert len(METRIC_ORDER) == 5 and set(METRIC_ORDER) == set(BASELINES)
    feats = {"Rq_T_nm": 0.4, "snr_Rq": 5.0, "lapvar_T_nm2": 0.03, "brenner_T_nm2": 0.01}
    tbl = baseline_table(feats, 72.5)
    assert tbl["raw_Proposed_Q"] == 72.5 and tbl["oriented_Proposed_Q"] == 72.5
    assert tbl["oriented_Rq_smoothness"] == -0.4  # smoother (lower Rq) -> higher oriented value
    assert tbl["oriented_SNR_Rq"] == 5.0
    assert tbl["oriented_Laplacian_variance"] == 0.03
    assert tbl["oriented_Brenner_gradient"] == 0.01
