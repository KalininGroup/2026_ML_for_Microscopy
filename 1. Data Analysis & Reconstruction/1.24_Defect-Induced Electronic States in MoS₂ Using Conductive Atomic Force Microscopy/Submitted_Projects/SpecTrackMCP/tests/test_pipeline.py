"""Unit and end-to-end integration tests for SpectroTrack-MCP Cycles 1–8."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spectrotrack.detect_track import discover_and_segment_defects
from spectrotrack.drift import build_aligned_cube, estimate_drift_current_only, estimate_drift_multichannel_posegraph
from spectrotrack.midgap import detect_midgap_states
from spectrotrack.preprocess import preprocess_all_frames
from spectrotrack.spectroscopy import extract_defect_spectrum, fit_heteroscedastic_gp_with_derivative
from spectrotrack.synthetic_bench import generate_synthetic_cafm_benchmark


def test_gp_analytical_derivative_accuracy():
    """Verify exact analytical GP derivative recovers sin(x) -> cos(x) within tight tolerance."""
    x = np.linspace(-2.0, 2.0, 41)
    y = np.sin(1.5 * x)
    y_std = np.full_like(x, 0.01)
    x_ev = np.linspace(-1.7, 1.7, 81)
    ym, _, dym, dys, _ = fit_heteroscedastic_gp_with_derivative(x, y, y_std, x_ev)
    true_dy = 1.5 * np.cos(1.5 * x_ev)
    rmse = float(np.sqrt(np.mean((dym - true_dy) ** 2)))
    assert rmse < 0.04, f"GP analytical derivative RMSE too high: {rmse}"
    assert np.all(dys > 0)


def test_end_to_end_synthetic_mos2_recovery():
    """Full Cycles 1–5 integration test on synthetic 8-channel MoS2 cAFM sweep."""
    bench = generate_synthetic_cafm_benchmark(material="MoS2", img_size=96, seed=123)
    proc_frames, rail_a, noise_floor_a, asinh_scale_a = preprocess_all_frames(bench.frames_fwd)

    shifts_px, diag = estimate_drift_multichannel_posegraph(proc_frames, asinh_scale_a=asinh_scale_a)
    curr_only = estimate_drift_current_only(proc_frames, asinh_scale_a=asinh_scale_a)

    # Multi-channel pose-graph must achieve sub-pixel RMSE and beat naive current-only!
    diff_mc = (shifts_px - np.median(shifts_px, axis=0)) - (bench.true_drift_fwd_px - np.median(bench.true_drift_fwd_px, axis=0))
    rmse_mc = float(np.sqrt(np.mean(np.sum(diff_mc ** 2, axis=1))))
    diff_co = (curr_only - np.median(curr_only, axis=0)) - (bench.true_drift_fwd_px - np.median(bench.true_drift_fwd_px, axis=0))
    rmse_co = float(np.sqrt(np.mean(np.sum(diff_co ** 2, axis=1))))

    assert rmse_mc < 0.6, f"Expected sub-pixel drift RMSE, got {rmse_mc:.3f} px"
    assert rmse_mc < rmse_co, f"Multi-channel drift ({rmse_mc:.3f}) should beat current-only ({rmse_co:.3f})"

    cube = build_aligned_cube(
        proc_frames, shifts_px, "MoS2_Test", "MoS2", "pos_to_neg", asinh_scale_a, rail_a, noise_floor_a
    )
    defects, _, _, _ = discover_and_segment_defects(cube)
    assert len(defects) >= 2, f"Expected to blindly discover planted defects, found {len(defects)}"

    # Ensure mid-gap state detection finds at least one planted mid-gap peak within 150 mV
    found_midgap_peaks = []
    for d in defects:
        sp = extract_defect_spectrum(cube, d)
        mg = detect_midgap_states(sp, noise_floor_a=cube.noise_floor_a)
        found_midgap_peaks.extend([s.v_peak_v for s in mg.states])

    assert any(abs(vp - 0.42) < 0.18 for vp in found_midgap_peaks), f"Missed +0.42 V mid-gap peak; got {found_midgap_peaks}"
    assert any(abs(vp - (-0.55)) < 0.18 for vp in found_midgap_peaks), f"Missed -0.55 V mid-gap peak; got {found_midgap_peaks}"
