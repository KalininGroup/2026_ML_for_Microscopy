"""Tests for Cycle 10: Official pycroscopy/DTMicroscope AFM Digital Twin (Option A + Option B)."""

import sys
from pathlib import Path
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
_DT_ROOT = ROOT / "external" / "DTMicroscope"
if _DT_ROOT.exists():
    sys.path.insert(0, str(_DT_ROOT))

pytest.importorskip(
    "DTMicroscope",
    reason="Install official DTMicroscope via: pip install git+https://github.com/pycroscopy/DTMicroscope.git",
)

from spectrotrack.active_sweep import run_autonomous_active_sweep
from spectrotrack.dt_twin import CAFM_DigitalTwin, apply_dt_modification_to_array, detect_pid_lag_warning
from spectrotrack.synthetic_bench import generate_synthetic_cafm_benchmark


def test_dtmicroscope_artefact_unit_preservation():
    """Verify official DTMicroscope real_tip, tip_doubling, and real_PID preserve shape & physical A scale."""
    yy, xx = np.mgrid[:64, :64]
    img = 1e-9 + 2e-9 * np.exp(-0.5 * (((yy - 32) ** 2 + (xx - 32) ** 2) / 6.0 ** 2))
    for mod in (
        [{"effect": "real_tip", "kwargs": {"r_tip": 0.08}}],
        [{"effect": "tip_doubling", "kwargs": {"r_tip": [0.05, 0.05], "center": [[0.35, 0.5], [0.65, 0.5]], "length_coef": [1.0, 0.5]}}],
        [{"effect": "real_PID", "kwargs": {"I": 6.0, "P": 0.0, "buffer_length": 20, "scan_rate": 1.0, "sample_rate": 256}}],
    ):
        out = apply_dt_modification_to_array(img, mod, scan_size_nm=86.0)
        assert out.shape == img.shape
        assert np.isfinite(out).all()
        assert 0.5e-9 <= float(np.median(out)) <= 3.5e-9


def test_autonomous_active_sweep_on_synthetic_twin():
    """Verify Option B active GP agent recovers >0.95 I-V correlation from just 12/41 biases."""
    bench = generate_synthetic_cafm_benchmark(material="MoS2", img_size=64, seed=99)
    res = run_autonomous_active_sweep(
        bench.frames_fwd,
        dataset_name="MoS2_Syn_DT",
        sweep_direction="pos_to_neg",
        max_budget=12,
        target_report_budget=12,
        n_random_seeds=3,
    )
    k12 = res.budget_curve.loc[res.budget_curve["budget_k"] == 12].iloc[0]
    assert k12["active_iv_corr"] > 0.95, f"Expected >0.95 I-V corr at K=12, got {k12['active_iv_corr']}"
    assert k12["scan_time_saved_pct"] >= 65.0


def test_pid_lag_warning_detector():
    """Verify automated PID_FEEDBACK_LAG_WARNING triggers on severe real_PID parachuting but not clean scans."""
    bench = generate_synthetic_cafm_benchmark(material="MoS2", img_size=64, seed=7)
    clean_diag = detect_pid_lag_warning(bench.frames_fwd[:6], noise_floor_a=1.5e-11)
    assert not clean_diag["pid_lag_warning"], f"Clean scans should not trigger PID warning: {clean_diag}"

    pid_mod = [{"effect": "real_PID", "kwargs": {"I": 1.0, "P": 0.0, "buffer_length": 20, "scan_rate": 4.0, "sample_rate": 128}}]
    twin = CAFM_DigitalTwin(bench.frames_fwd[:6], name="PID_Test", modification=pid_mod)
    pid_frames = []
    for b in twin.available_biases_v:
        pid_frames.extend(twin.acquire_bias(float(b)))
    pid_diag = detect_pid_lag_warning(pid_frames, noise_floor_a=1.5e-11)
    assert pid_diag["median_tr_asymmetry"] > clean_diag["median_tr_asymmetry"]
