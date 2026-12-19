"""Validation-suite tests: solver cross-check, limits and synthetic recovery."""

from __future__ import annotations

import numpy as np

from thermal_drift.validation import (
    validate_against_solve_ivp,
    validate_limit_cases,
    validate_synthetic_injection,
    validate_time_step_invariance,
)


def test_full_validation_suite_passes_on_synthetic_scope(model_cfg, nominal_programme, scan_cfg_light):
    solver = validate_against_solve_ivp(model_cfg, nominal_programme, step_s=1.0, return_series=True)
    assert solver["pass"] is True
    series = solver["series"]
    assert series["time_s"].shape == (solver["n_eval_times"],)
    for nid in ("stage", "holder", "scanner", "ambient"):
        assert series["abs_error_by_node_C"][nid].shape == series["time_s"].shape
        assert np.all(series["abs_error_by_node_C"][nid] >= 0.0)

    tsi = validate_time_step_invariance(model_cfg, nominal_programme)
    assert tsi["pass"] is True
    assert len(tsi["records"]) == 4
    assert tsi["max_abs_dz_diff_nm"] < tsi["tolerance_dz_nm"]

    limits = validate_limit_cases(model_cfg, nominal_programme)
    assert limits["zero_excitation"]["pass"] is True
    assert limits["zero_excitation"]["max_abs_displacement"] == 0.0
    assert limits["long_time_equilibrium"]["pass"] is True
    assert limits["long_time_equilibrium"]["max_abs_temperature_residual_C"] < limits["long_time_equilibrium"]["threshold_C"]
    assert limits["long_time_equilibrium"]["horizon_s"] > 10.0 * limits["long_time_equilibrium"]["slowest_time_constant_s"]

    injection = validate_synthetic_injection(
        scan_cfg_light, shift_x_px=3.5, shift_y_px=-2.0, offset_nm=18.0,
        tolerance_px=0.35, tolerance_nm=0.05,
    )
    assert injection["pass"] is True
    assert injection["error_offset_nm"] < 1e-9
    assert abs(injection["error_dx_px"]) <= 0.35
    assert abs(injection["error_dy_px"]) <= 0.35
    assert injection["phase_correlation_peak"] > 0.2


def test_injection_validator_fails_when_tolerance_is_unreasonably_tight(scan_cfg_light):
    """The validator reports failure rather than hiding an out-of-tolerance recovery."""
    tight = validate_synthetic_injection(
        scan_cfg_light, shift_x_px=3.5, shift_y_px=-2.0, offset_nm=18.0,
        tolerance_px=0.001, tolerance_nm=0.001,
    )
    assert tight["pass"] is False
    assert tight["error_dx_px"] > 0.001
