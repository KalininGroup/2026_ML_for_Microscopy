# SPDX-License-Identifier: MIT
"""Regression and mutation tests for scripts/recompute_benchmark_stats.py."""
from __future__ import annotations

import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/recompute_benchmark_stats.py"


def _load_mod():
    spec = importlib.util.spec_from_file_location("recompute_benchmark_stats_mod", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _resolve_results_pair() -> tuple[Path, Path]:
    pub_cases = ROOT / "results/per_case_metrics.json"
    pub_sum = ROOT / "results/benchmark_summary.json"
    if pub_cases.is_file() and pub_sum.is_file():
        return pub_cases, pub_sum
    return (
        ROOT / "submission/challenge_3_5/per_case_metrics_public.json",
        ROOT / "submission/challenge_3_5/benchmark_summary_public.json",
    )


def test_recompute_benchmark_stats_matches_summary() -> None:
    cases, summary = _resolve_results_pair()
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--per-case", str(cases), "--summary", str(summary)],
        capture_output=True,
        text=True,
        check=True,
        cwd=str(ROOT),
    )
    assert "PASS: regenerated and verified" in proc.stdout


def test_recompute_benchmark_stats_rejects_corrupted_published_fields() -> None:
    mod = _load_mod()
    cases_p, sum_p = _resolve_results_pair()
    per_case = json.loads(cases_p.read_text(encoding="utf-8"))
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    recomputed = mod.recompute_all(per_case)

    # 1. Missing calibration section must fail closed
    bad_cal = copy.deepcopy(per_case)
    del bad_cal["calibration_gp_summary"]
    with pytest.raises(KeyError):
        mod.recompute_all(bad_cal)

    # 2. Corrupted bulk degradation count in summary must fail closed
    bad_bulk = copy.deepcopy(summary)
    bad_bulk["held_out_synthetic_noisy_n20"]["Adaptive-Z operator GP"]["noisy_bulk_degraded_gt5pct_count"] = 999
    with pytest.raises(AssertionError):
        mod.verify_against_summary(recomputed, bad_bulk)

    # 3. Corrupted Sader-Jarvis experimental RMSE must fail closed
    bad_sj = copy.deepcopy(summary)
    bad_sj["held_out_real_copc_16_tiles"]["df_rmse_hz"]["Uniform grid (Sader-Jarvis)"]["full"] = 999.0
    with pytest.raises(AssertionError):
        mod.verify_against_summary(recomputed, bad_sj)

    # 4. Corrupted stress cell must fail closed
    bad_stress = copy.deepcopy(summary)
    bad_stress["out_of_model_stress_n10_reusing_tuning_surfaces"]["bulk_law_mismatch"]["Uniform grid (Tikhonov)"]["apex_nrmse"] = 999.0
    with pytest.raises(AssertionError):
        mod.verify_against_summary(recomputed, bad_stress)

    # 5. Subtle 4th-decimal tamper (0.013504689 -> 0.0136) must fail closed under 1e-6 tolerance
    bad_4th = copy.deepcopy(summary)
    bad_4th["held_out_synthetic_noisy_n20"]["Uniform grid (Tikhonov)"]["total_nrmse_mean"] = 0.0136
    with pytest.raises(AssertionError):
        mod.verify_against_summary(recomputed, bad_4th)

    # 6. Deleted archived preliminary dynamics-ablation block must fail closed
    bad_prelim = copy.deepcopy(summary)
    del bad_prelim["preliminary_dynamics_ablation"]
    with pytest.raises(AssertionError):
        mod.verify_against_summary(recomputed, bad_prelim)

    # 7. Zeroed archived held-out interval coverage must fail closed
    bad_cov = copy.deepcopy(summary)
    bad_cov["prediction_interval_calibration"]["held_out_n20_u_total_coverage_pct"] = 0.0
    with pytest.raises(AssertionError):
        mod.verify_against_summary(recomputed, bad_cov)
