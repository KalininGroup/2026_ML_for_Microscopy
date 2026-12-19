"""Comprehensive physics, numerical convergence, energy conservation, TEM, and CLI tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from mic3.data import resolve_data_dir, resolve_starter_file
from mic3.movies import analyze_movies
from mic3.provenance import ProvenanceRecord, export_markdown, log_provenance
from mic3.thermal import (
    GeometryParams,
    MaterialParams,
    beam_irradiance_azimuthal_avg,
    calibrate_eels_cw,
    hole_beam_overlap_fraction,
    run_uncertainty_ensemble,
    solve_0d_rc,
    solve_2d_pde,
    solve_2d_steady_state_center,
    verify_production_solver_checks,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
EELS_CSV = resolve_starter_file("figure-s10-cw-mose2-eels.csv", REPO_ROOT / "data")


def test_production_solver_analytical_convergence_and_energy_conservation():
    """Verify analytical disk limit, mesh/time convergence, energy balance, and ablations."""
    mat_cal, _ = calibrate_eels_cw(EELS_CSV)
    checks = verify_production_solver_checks(mat_cal)

    # 1. Production-solver analytical isothermal-rim uniform-flux disk benchmark
    assert checks["production_analytical_disk"]["rel_error_center"] < 2e-3
    assert checks["production_analytical_disk"]["max_abs_error_K"] < 0.02

    # 2. Spatial mesh convergence (50/110 -> 200/440 cells)
    assert checks["mesh_convergence_s2_300us"]["delta_50_to_200_k"] < 0.05

    # 3. Temporal step convergence (1x -> 2x timesteps)
    assert checks["time_convergence_s2_300us"]["delta_1x_to_2x_k"] < 0.25

    # 4. Integrated energy conservation (machine-precision Backward Euler flux balance)
    assert checks["energy_conservation_s2_300us"]["rel_error"] < 1e-12

    # 5. Physics ablations have the right physical sign (contact R & decreasing k(T) raise peak T)
    assert checks["ablations_s2_300us"]["contact_resistance_contribution_k"] > 5.0
    assert checks["ablations_s2_300us"]["nonlinear_k_contribution_k"] > 3.0

    # 6. Lateral beam offset monotonically reduces absorbed power and center T
    offsets = checks["beam_offset_sensitivity_s2_300us"]
    assert offsets[0]["t_end_center_k"] > offsets[1]["t_end_center_k"] > offsets[2]["t_end_center_k"]


def test_gaussian_beam_conservation_and_hole_overlap():
    """Verify azimuthal Gaussian average integrates to total power P0 and hole overlap ~15%."""
    geom = GeometryParams()
    r = np.linspace(0.0, 60e-6, 12000)
    p0 = 9.2e-3
    irrad = beam_irradiance_azimuthal_avg(r, p0, geom)
    total_integrated = float(np.trapezoid(2.0 * np.pi * r * irrad, r))
    assert abs(total_integrated - p0) / p0 < 1e-4

    f_hole = hole_beam_overlap_fraction(geom)
    assert 0.145 < f_hole < 0.155


def test_zero_power_baseline_conservation_full_matrix_solve():
    """Check 1: 0 mW executes the full production tridiagonal solver and remains flat at T0."""
    geom = GeometryParams()
    mat = MaterialParams(calibration_factor=0.12)
    res = solve_2d_pde("MoSe2", 0.0, 10000.0, t0_k=298.0, has_precursor=True, geom=geom, mat=mat)
    assert np.allclose(res.t_center_k, 298.0, atol=1e-12)
    assert np.allclose(res.t_film_edge_k, 298.0, atol=1e-12)
    assert np.allclose(res.t_support_rim_k, 298.0, atol=1e-12)
    assert np.allclose(res.t_0d_k, 298.0, atol=1e-12)
    assert res.delta_t_film_k == pytest.approx(0.0, abs=1e-12)
    assert res.delta_t_contact_k == pytest.approx(0.0, abs=1e-12)


def test_0d_rc_matches_numerical_ode():
    """Verify analytical 0D RC solution matches scipy Radau ODE integration."""
    times = np.linspace(0.0, 20e-3, 200)
    t_curve = solve_0d_rc(
        power_abs_w=1.2e-4,
        pulse_width_s=10e-3,
        c_eff_j_per_k=1.25e-10,
        g_eff_w_per_k=4.8e-7,
        t0_k=298.0,
        times_s=times,
        verify_ode=True,
    )
    assert t_curve[0] == pytest.approx(298.0)
    assert t_curve.max() > 500.0
    assert t_curve[-1] < t_curve.max()


def test_cw_eels_calibration_and_loo_cv():
    """Check 2: Bare MoSe2 CW EELS fit & LOO-CV agree with published ~17 K/mW."""
    mat_cal, cal = calibrate_eels_cw(EELS_CSV)
    assert 15.5 <= cal.eels_slope_origin_k_per_mw <= 18.0
    assert 15.5 <= cal.model_slope_k_per_mw <= 18.0
    assert cal.rmse_k < 30.0
    assert cal.loo_cv_rmse_k < 40.0
    assert len(cal.residuals_k) == 7
    assert 0.05 < mat_cal.calibration_factor < 1.0


def test_separated_film_and_contact_drops_and_cooling():
    """Verify T(0) > T(R^-) > T(R^+), additive decomposition, ordering, and monotonic cooling."""
    mat_cal, _ = calibrate_eels_cw(EELS_CSV)
    r_s1 = solve_2d_pde("graphene", 9.2, 10000.0, 298.0, True, mat=mat_cal)
    r_s2_10 = solve_2d_pde("MoSe2", 9.2, 10000.0, 298.0, True, mat=mat_cal)
    r_s2_300 = solve_2d_pde("MoSe2", 9.2, 300.0, 298.0, True, mat=mat_cal)

    assert r_s1.t_end_center_k < r_s2_300.t_end_center_k < r_s2_10.t_end_center_k
    for r in (r_s1, r_s2_10, r_s2_300):
        assert r.t_end_center_k > r.t_end_film_edge_k > r.t_end_support_rim_k > 298.0
        assert r.delta_t_film_k + r.delta_t_contact_k == pytest.approx(r.delta_t_center_to_support_k, abs=1e-9)

    # Film-side drop is strictly smaller than combined center-to-support drop
    assert r_s2_300.delta_t_film_k < r_s2_300.delta_t_center_to_support_k - 10.0

    # Monotonic cooling after turn-off
    post_mask = r_s2_300.times_s >= 300e-6
    assert np.all(np.diff(r_s2_300.t_center_k[post_mask]) <= 1e-6)
    assert r_s2_300.t_center_k[-1] < r_s2_300.t_end_center_k - 50.0


def test_paired_monte_carlo_direction_and_bounds():
    """Verify paired MC pulse-width reduction is positive across all sampled draws."""
    ens = run_uncertainty_ensemble(EELS_CSV, n_samples=12, seed=42)
    pr = ens["paired"]
    assert pr["frac_draws_300us_cooler_than_10ms"] == pytest.approx(1.0)
    assert 35.0 < pr["center_reduction_10ms_minus_300us_k"]["p50"] < 90.0
    assert 0.60 < pr["retained_temp_rise_fraction"]["p50"] < 0.88


def test_cli_adjustable_and_empty_data_dir_fallback(tmp_path: Path):
    """Verify CLI accepts custom power/pulse/offset and works cleanly with an EMPTY --data-dir."""
    empty_data = tmp_path / "empty_data"
    empty_data.mkdir()
    proc = subprocess.run(
        [
            sys.executable, "-m", "mic3.cli",
            "--data-dir", str(empty_data),
            "--substrate", "MoSe2",
            "--power-mw", "12.0",
            "--pulse-width-us", "500",
            "--beam-offset-um", "1.0",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    sim = payload["simulation"]
    assert sim["power_mw"] == pytest.approx(12.0)
    assert sim["pulse_width_us"] == pytest.approx(500.0)
    assert sim["delta_t_film_k"] > 0.0
    assert sim["delta_t_contact_k"] > 0.0


def test_tem_movies_registered_controls_when_present():
    """Verify registered multi-frame controls, S1 ~0.7 nm order, and honest S2 f80/f0 ratio."""
    mv = analyze_movies(REPO_ROOT / "data", download_if_missing=False)
    if not mv.movies_available:
        pytest.skip("Movies S1/S2 not downloaded in data/movies/")
    assert len(mv.s1_controls) == 7
    assert len(mv.s2_controls) == 7
    assert 0.55 <= mv.s1_fft_d_nm <= 0.85
    assert mv.s1_line_profile is not None
    assert 0.55 <= mv.s1_line_profile.mean_spacing_nm <= 0.85
    # Verify honest registered S2 f80/f0 ratio (~1.3-1.5x, NOT overclaimed >3x)
    assert 1.0 < mv.s2_frame80_over_frame0_ratio < 2.0
    # Verify S1 shows clear emergence above amorphous 0 mW baseline
    assert mv.s1_frame80_over_frame0_ratio > 3.0


def test_cw_leveling_off_vs_300us_transient():
    """Verify 10 ms reaches ~95% of CW steady state while 300 us remains transient (~66%)."""
    geom = GeometryParams()
    mat_cal, _ = calibrate_eels_cw(EELS_CSV, geom, MaterialParams())
    cw_k = solve_2d_steady_state_center("MoSe2", 9.2, 298.0, True, geom, mat_cal)
    r_10 = solve_2d_pde("MoSe2", 9.2, 10000.0, 298.0, True, geom, mat_cal)
    r_300 = solve_2d_pde("MoSe2", 9.2, 300.0, 298.0, True, geom, mat_cal)

    frac_10 = (r_10.t_end_center_k - 298.0) / (cw_k - 298.0)
    frac_300 = (r_300.t_end_center_k - 298.0) / (cw_k - 298.0)
    assert 0.90 < frac_10 < 0.99
    assert 0.55 < frac_300 < 0.78


def test_resolve_data_dir_and_provenance_roundtrip(tmp_path: Path, monkeypatch):
    """Verify environment data-dir override and literature provenance JSONL->Markdown export."""
    monkeypatch.setenv("MIC3_DATA_DIR", str(tmp_path))
    assert resolve_data_dir() == tmp_path.resolve()

    jsonl = tmp_path / "provenance.jsonl"
    md = tmp_path / "PROVENANCE.md"
    rec = ProvenanceRecord(
        question="MoSe2 in-plane thermal conductivity at 300 K",
        citation="Zhang et al., ACS AMI 2015",
        passage="Suspended monolayer MoSe2 exhibits k = 59 +/- 18 W/mK.",
        conditions="Suspended 1L MoSe2, 300 K",
        decision_changed="Set k_mose2_300 = 59 W/mK",
    )
    log_provenance(rec, jsonl)
    export_markdown(jsonl, md)
    text = md.read_text(encoding="utf-8")
    assert "Zhang et al., ACS AMI 2015" in text
    assert "k_mose2_300 = 59 W/mK" in text
