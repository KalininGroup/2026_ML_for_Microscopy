"""Thermal network, thermomechanical mapping and limit-case tests."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from thermal_drift.mechanics import AXES, DriftModel
from thermal_drift.pipeline import simulate
from thermal_drift.thermal import Programme, SensorBank, ThermalRCNetwork
from thermal_drift.validation import (
    validate_against_solve_ivp,
    validate_limit_cases,
    validate_time_step_invariance,
)


def _constant_programme(T: float, times: np.ndarray, hold_start: float, hold_end: float) -> Programme:
    return Programme(
        name="constant_test",
        times_s=np.asarray(times, dtype=float),
        temperatures_C=np.full(len(times), float(T), dtype=float),
        hold_start_s=float(hold_start),
        hold_end_s=float(hold_end),
        phases={"hold": (float(hold_start), float(hold_end))},
    )


def test_zero_excitation_gives_zero_displacement_and_zero_rates(model_cfg, nominal_cfg):
    """Limit case: a programme fixed at ambient produces zero drift and rates."""
    prog = Programme.from_config(nominal_cfg)
    zero = Programme(
        name="zero_excitation",
        times_s=prog.times_s.copy(),
        temperatures_C=np.full_like(prog.temperatures_C, float(model_cfg["ambient_temperature_C"])),
        hold_start_s=prog.hold_start_s,
        hold_end_s=prog.hold_end_s,
        phases=dict(prog.phases),
    )
    res = simulate(model_cfg, zero, scan_config=None, time_step_s=2.0)
    for key in ("dx_um", "dy_um", "dz_nm"):
        assert np.max(np.abs(res.drift[key])) < 1e-12, key
    for key in ("dx_dot_um_per_s", "dy_dot_um_per_s", "dz_dot_nm_per_s"):
        assert np.max(np.abs(res.rates[key])) < 1e-12, key
    for nid in res.network.node_ids:
        assert np.max(np.abs(res.theta[nid])) < 1e-12
    # Noise-free virtual sensor expectation equals the ambient temperature.
    for ch in res.sensors["channels"]:
        assert np.max(np.abs(ch["temperature_model_C"] - model_cfg["ambient_temperature_C"])) < 1e-12
    # Sensor noise itself still exists (it is additive readout noise, not drift).
    assert any(np.std(ch["noise_C"]) > 1e-4 for ch in res.sensors["channels"])


def test_long_time_constant_heating_reaches_analytical_equilibrium(model_cfg):
    """Limit case: constant heating at long time matches the steady-state solve."""
    network = ThermalRCNetwork.from_config(model_cfg)
    drift_model = DriftModel.from_config(model_cfg, network.node_ids)
    tau_slow = float(np.max(network.time_constants_s))
    T_prog = 37.0
    t_end = 15.0 * tau_slow
    prog = _constant_programme(T_prog, np.array([0.0, t_end]), 0.0, t_end)
    theta_end = network.propagate([t_end], prog)[0]
    theta_ss = network.steady_state_excess(T_prog - network.ambient_temperature_C)
    assert np.max(np.abs(theta_end - theta_ss)) < 1e-5, (theta_end, theta_ss)
    # Equilibrium is a true fixed point: derivative is zero.
    theta_dot = network.derivative(theta_ss, T_prog - network.ambient_temperature_C)
    assert np.max(np.abs(theta_dot)) < 1e-12
    # Displacement at equilibrium is B @ theta_ss, in declared units.
    d = drift_model.displacement_components(theta_ss)
    expected_um = drift_model.coeff_um_per_K @ theta_ss
    assert np.isclose(d["dx_um"], expected_um[0], atol=1e-12)
    assert np.isclose(d["dy_um"], expected_um[1], atol=1e-12)
    assert np.isclose(d["dz_nm"], 1000.0 * expected_um[2], atol=1e-9)
    # Also verify via the limit-case validator used in the report.
    limits = validate_limit_cases(model_cfg, Programme.from_config({
        "name": "nominal",
        "waypoints": [{"time_s": t, "temperature_C": T} for t, T in ((0, 25), (240, 37), (540, 37), (780, 25), (1020, 25))],
        "phases": [{"name": "hold", "start_s": 240, "end_s": 540}],
    }))
    assert limits["zero_excitation"]["pass"] is True
    assert limits["long_time_equilibrium"]["pass"] is True
    assert limits["long_time_equilibrium"]["max_abs_temperature_residual_C"] < 1e-5


def test_continued_drift_during_constant_temperature_plateau(model_cfg, nominal_programme):
    """After the stage programme is flat (and stage node nearly settled) drift continues."""
    res = simulate(model_cfg, nominal_programme, scan_config=None, time_step_s=1.0)
    s = res.summary
    th, d = s["thermal"], s["drift"]
    hs = nominal_programme.hold_start_s
    he = nominal_programme.hold_end_s

    # At hold onset + 20 s the stage node is already above 92% of the 12 K step
    # (within 1 K of the 37 C setpoint), and remains on the flat programmed plateau.
    assert th["stage_fraction_of_step_at_hold_plus_20s"] > 0.90
    assert th["stage_fraction_of_step_at_hold_plus_20s"] < 1.0
    assert abs(th["T_stage_hold_plus_20s_C"] - 37.0) < 1.0
    assert np.isclose(res.T_programme_C[np.argmin(np.abs(res.time_s - (hs + 20.0)))], 37.0)

    # Drift continues while the programme is constant: nonzero rates at hold+20 s.
    assert d["dz_rate_hold_start_plus_20s_nm_per_s"] > 0.20  # nm/s, upward
    assert d["dx_rate_hold_start_plus_20s_um_per_s"] > 3e-4  # um/s
    assert d["dy_rate_hold_start_plus_20s_um_per_s"] > 3e-4
    # Independent check from the state equation at hold+20 s.
    t20 = hs + 20.0
    theta20 = res.network.propagate([t20], nominal_programme)[0]
    theta_dot20 = res.network.derivative(theta20, 37.0 - res.network.ambient_temperature_C)
    r20 = res.drift_model.rate_components(theta_dot20)
    assert np.isclose(r20["dz_dot_nm_per_s"], d["dz_rate_hold_start_plus_20s_nm_per_s"], rtol=1e-10, atol=1e-12)
    assert np.isclose(r20["dx_dot_um_per_s"], d["dx_rate_hold_start_plus_20s_um_per_s"], rtol=1e-10, atol=1e-12)

    # Cumulative displacement change across the hold is substantial on all axes.
    assert d["dz_change_during_hold_nm"] > 25.0
    assert d["dx_change_during_hold_um"] > 0.03
    assert d["dy_change_during_hold_um"] > 0.02
    assert d["dz_hold_end_nm"] > d["dz_hold_start_nm"]
    assert d["dx_hold_end_um"] > d["dx_hold_start_um"]
    # At the end of the hold the holder has done only part of its remaining rise.
    assert 0.5 < th["holder_thermal_completion_at_hold_end"] < 0.95
    # Rates change during hold (not a constant-velocity drift): lateral rate reverses sign.
    assert d["dx_rate_hold_start_um_per_s"] > 0
    assert d["dx_rate_hold_end_um_per_s"] < 0
    assert d["dz_rate_hold_start_nm_per_s"] > d["dz_rate_hold_end_nm_per_s"]
    assert abs(d["dz_rate_hold_end_nm_per_s"]) > 1e-3
    # Hold is exactly the programmed 300 s interval.
    assert hs == 240.0 and he == 540.0


def test_units_sign_conventions_and_linear_mapping(model_cfg):
    """Check native units (um, nm), linearity and expected sign of each coefficient."""
    network = ThermalRCNetwork.from_config(model_cfg)
    dm = DriftModel.from_config(model_cfg, network.node_ids)
    idx = network.index
    theta = np.zeros((2, 4))
    theta[0, idx["holder"]] = 1.0
    theta[1, idx["scanner"]] = 1.0
    d = dm.displacement_components(theta)
    # One kelvin on the holder gives exactly the configured holder column.
    assert np.isclose(d["dx_um"][0], model_cfg["thermomechanical_coefficients_um_per_K"]["x"]["holder"], atol=1e-15)
    assert np.isclose(d["dy_um"][0], model_cfg["thermomechanical_coefficients_um_per_K"]["y"]["holder"], atol=1e-15)
    assert np.isclose(d["dz_nm"][0], 1000.0 * model_cfg["thermomechanical_coefficients_um_per_K"]["z"]["holder"], atol=1e-12)
    # Scanner expansion is assigned negative apparent coefficients on all axes.
    assert d["dx_um"][1] < 0 and d["dy_um"][1] < 0 and d["dz_nm"][1] < 0
    # Linearity: doubling the temperature excess doubles displacement.
    d2 = dm.displacement_components(2.0 * theta)
    assert np.allclose(d2["dx_um"], 2.0 * d["dx_um"])
    assert np.allclose(d2["dz_nm"], 2.0 * d["dz_nm"])
    # Rates use the same coefficients per second.
    r = dm.rate_components(theta)
    assert np.allclose(r["dx_dot_um_per_s"], d["dx_um"])
    assert np.allclose(r["dz_dot_nm_per_s"], d["dz_nm"])
    # Table rows document um/K and nm/K explicitly for all axes.
    rows = dm.table_rows()
    assert len(rows) == 3 * len(network.node_ids)
    for row in rows:
        assert np.isclose(row["coefficient_nm_per_K"], 1000.0 * row["coefficient_um_per_K"])
    # Custom matrix checks the generic "um/K -> nm" conversion independent of config values.
    custom = DriftModel(("stage", "holder", "scanner", "ambient"), np.array([[1.0, 0, 0, 0], [0, 2.0, 0, 0], [0.003, 0, 0, 0]]))
    one_stage = np.array([1.0, 0, 0, 0])
    cd = custom.displacement_components(one_stage)
    assert np.isclose(cd["dx_um"], 1.0) and np.isclose(cd["dz_nm"], 3.0) and cd["dy_um"] == 0.0


def test_matrix_exponential_matches_independent_ode_solver(model_cfg, nominal_programme):
    """Numerical consistency: exact piecewise-linear expm vs scipy DOP853."""
    out = validate_against_solve_ivp(model_cfg, nominal_programme, step_s=1.0)
    assert out["pass"] is True
    assert out["max_abs_temperature_error_C"] < 1e-6
    assert out["max_abs_dz_error_nm"] < 1e-3
    assert out["max_abs_dx_error_um"] < 1e-6


def test_output_time_step_invariance(model_cfg, nominal_programme):
    """Output sampling step must not change physical values at common times."""
    out = validate_time_step_invariance(model_cfg, nominal_programme, steps_s=(2.0, 1.0, 0.5, 0.25))
    assert out["pass"] is True
    assert out["max_abs_dz_diff_nm"] < 1e-6
    assert out["max_abs_dx_diff_um"] < 1e-9


def test_network_stability_and_time_constants(model_cfg):
    network = ThermalRCNetwork.from_config(model_cfg)
    assert network.L.shape == (4, 4)
    assert np.allclose(network.L, network.L.T, atol=1e-15)
    assert np.all(np.linalg.eigvalsh(network.L) > 0)
    assert np.all(network.eigenvalues < 0)
    assert len(network.time_constants_s) == 4
    assert np.all(np.diff(network.time_constants_s) > 0)
    assert np.allclose(network.time_constants_s, [7.7254, 13.1139, 108.225, 495.054], rtol=1e-3)
    # Matrix exponential propagation agrees with an independently built augmented
    # matrix exponential on a non-uniform time grid with unsorted requests.
    prog = Programme.from_config({
        "name": "p", "waypoints": [{"time_s": 0, "temperature_C": 25}, {"time_s": 100, "temperature_C": 35}, {"time_s": 250, "temperature_C": 35}],
        "phases": [{"name": "hold", "start_s": 100, "end_s": 250}],
    })
    req = np.array([250.0, 0.0, 100.0, 37.3, 199.1])
    got = network.propagate(req, prog)
    # Independent dense RK45 (different solver family) at the same times.
    from scipy.integrate import solve_ivp

    def rhs(t, y):
        u = float(prog.excess_at(t, network.ambient_temperature_C))
        return network.A @ y + network.b * u

    sol = solve_ivp(rhs, (0.0, 250.0), np.zeros(4), method="RK45", t_eval=np.sort(req), rtol=1e-10, atol=1e-12, max_step=1.0)
    expected = sol.y.T
    order = np.argsort(req)
    assert np.allclose(got[order], expected, atol=1e-6)


def test_virtual_sensor_noise_statistics_determinism_and_no_feedback(model_cfg, nominal_programme):
    """Virtual sensors: four channels, AR(1) noise, deterministic seeds, no feedback to drift."""
    res = simulate(model_cfg, nominal_programme, scan_config=None, time_step_s=2.0)
    bank = SensorBank.from_config(model_cfg, res.network.node_ids, model_cfg["ambient_temperature_C"])
    assert 1 <= len(bank.channels) <= 4
    assert [ch["id"] for ch in res.sensors["channels"]] == ["S1", "S2", "S3", "S4"]
    t_sens = res.sensors["time_s"]
    theta_sens = res.network.propagate(t_sens, nominal_programme)
    for bank_ch, ch in zip(bank.channels, res.sensors["channels"]):
        assert abs(float(np.sum(bank_ch.weights)) - 1.0) < 1e-12 and np.all(bank_ch.weights >= 0)
        expected_model = model_cfg["ambient_temperature_C"] + theta_sens @ bank_ch.weights
        assert np.allclose(ch["temperature_model_C"], expected_model, atol=1e-12)
        assert np.allclose(ch["temperature_observed_C"] - ch["temperature_model_C"], ch["noise_C"], atol=1e-12)
        n = ch["noise_C"]
        assert abs(float(np.std(n)) / bank_ch.noise_sigma_C - 1.0) < 0.12
        lag1 = float(np.corrcoef(n[:-1], n[1:])[0, 1])
        assert abs(lag1 - bank_ch.noise_ar1_rho) < 0.12
        # Coloured AR(1) noise has a larger finite-sample mean variance than white
        # noise (~sigma*sqrt((1+rho)/(1-rho)/N)); 0.35 sigma is a safe check.
        assert abs(float(np.mean(n))) < 0.35 * bank_ch.noise_sigma_C

    # Same seed => identical sensor realization.
    res_again = simulate(model_cfg, nominal_programme, scan_config=None, time_step_s=2.0)
    for a, b in zip(res.sensors["channels"], res_again.sensors["channels"]):
        assert np.array_equal(a["noise_C"], b["noise_C"])

    # Changing/removing sensor noise must not change the thermal/mechanical drift (open loop).
    cfg_noiseless = copy.deepcopy(model_cfg)
    for ch in cfg_noiseless["sensors"]["channels"]:
        ch["noise_sigma_C"] = 0.0
        ch["noise_ar1_rho"] = 0.0
        ch["seed"] = ch["seed"] + 999
    res_noiseless = simulate(cfg_noiseless, nominal_programme, scan_config=None, time_step_s=2.0)
    for key in ("dx_um", "dy_um", "dz_nm"):
        assert np.array_equal(res.drift[key], res_noiseless.drift[key])
    for ch in res_noiseless.sensors["channels"]:
        assert np.max(np.abs(ch["noise_C"])) == 0.0
        assert np.array_equal(ch["temperature_observed_C"], ch["temperature_model_C"])
    # Noise does enter the simulated readings (not silently dropped).
    assert any(np.std(ch["noise_C"]) > 0.005 for ch in res.sensors["channels"])
