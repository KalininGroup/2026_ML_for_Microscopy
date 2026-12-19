"""Real-data smoke tests; skipped cleanly when the read-only NHF dataset is absent."""
from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd
import pytest

from afm_quality import assess_image, load_calibration, load_scoring_config
from afm_quality.evaluation import evaluate_corruptions

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


@pytest.fixture(scope="module")
def first_nhf(data_dir):
    if data_dir is None:
        pytest.skip("real NHF dataset directory not available; real-data smoke tests skipped")
    files = sorted(data_dir.glob("*.nhf"))
    if not files:
        pytest.skip("no .nhf files found; real-data smoke tests skipped")
    return files[0]


def test_real_nhf_smoke_single_file(first_nhf, cfg, cal):
    res = assess_image(first_nhf, config=cfg, calibration=cal)
    assert 0.0 <= res["score"] <= 100.0
    for v in res["subscores"].values():
        assert 0.0 <= v <= 100.0
    f = res["features"]
    assert f["shape_rows"] == 500 and f["shape_cols"] == 500
    assert 0.001 < f["noise_sigma_nm"] < 5.0
    assert 0.001 < f["coh_mid_nm"] < 5.0
    assert -1.0 <= f["ncc_mid"] <= 1.0
    assert res["meta"]["raw_unit"] == "m" and res["meta"]["unit_scale_to_nm"] == 1e9
    assert res["meta"]["file"] == first_nhf.name
    assert isinstance(res["warnings"], list)


def test_real_results_tables_if_present(cfg, cal, data_dir):
    f = RESULTS / "real_scores.csv"
    if not f.exists():
        pytest.skip("results/real_scores.csv not generated yet; run run.py --all")
    real = pd.read_csv(f)
    assert len(real) == 40 and real["file"].nunique() == 40
    assert ((real["score"] > 0) & (real["score"] < 100)).all()
    for k in ("sub_detail", "sub_noise", "sub_line", "sub_consistency"):
        assert ((real[k] > 0) & (real[k] <= 100)).all()
    # real scans carry at most a few >6-sigma half-difference pixels (sparse outliers)
    assert real["spike_fraction"].max() < 5e-5
    assert (real["n_spike_pixels"].max() <= 5)
    assert set(real["session"]) == {"Albert", "Bob", "Clara", "Diana"}
    if data_dir is not None:
        ds_files = {p.name for p in data_dir.glob("*.nhf")}
        if ds_files:
            assert set(real["file"]) == ds_files
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_real"] == 40
    assert abs(summary["real_score"]["median"] - float(real["score"].median())) < 1e-9
    assert summary["orientation"]["best_by_band_counts"].get("same") == 40
    for fn in ("corruption_runs.csv", "corruption_summary.csv", "metric_severity_correlation.csv",
               "detail_preservation.csv", "cases.json", "feature_summary.csv", "session_summary.csv"):
        assert (RESULTS / fn).exists() and (RESULTS / fn).stat().st_size > 0


def test_quick_end_to_end_pipeline_on_one_real_scan(first_nhf, cfg, cal, corr_cfg, tmp_path):
    data_dir = first_nhf.parent
    res = evaluate_corruptions(data_dir=data_dir, cfg=cfg, cal=cal, corr_cfg=corr_cfg,
                               out_dir=tmp_path, families=["noise", "blur"], max_files=1, log=None)
    real = res["real"]
    corr = res["corruptions"]
    assert len(real) == 1 and len(corr) == len(corr_cfg["noise"]["levels"]) + len(corr_cfg["blur"]["levels"])
    assert (tmp_path / "real_scores.csv").exists() and (tmp_path / "summary.json").exists()
    s = res["summary"]
    assert s["n_real"] == 1
    assert "noise" in s["corruptions"] and "levels" in s["blur"]
    assert len(s["blur"]["levels"]) == len(corr_cfg["blur"]["levels"])
    # noise should decrease the score for every level on a real scan
    noise_rows = corr[corr["corruption"] == "noise"].sort_values("level")
    assert (noise_rows["score"].values < float(real["score"].iloc[0])).all()
    # heavy blur must score below clean on this scan
    b8 = corr[(corr["corruption"] == "blur") & np.isclose(corr["level"], 8.0)]["score"].iloc[0]
    assert b8 < float(real["score"].iloc[0])
    assert (tmp_path / "detail_preservation.csv").exists()
