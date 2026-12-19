"""Numerical and limiting-case checks for the one-temperature model."""

import json
import math

import numpy as np

from thermal import Scenario, gaussian_overlap, run_case, temperature_rise


def _check_error(label, error, tolerance):
    if not math.isfinite(error) or abs(error) > tolerance:
        raise AssertionError(f"{label} failed: error {error:.6g} exceeds {tolerance:.6g}.")


def run_physics_checks():
    """Return numerical diagnostics. The synthetic test case has known C, G and input power."""
    g_W_K = 5e-7
    c_J_K = 6e-11
    tau_s = c_J_K / g_W_K
    incident_mW = 9.2
    absorbed_fraction = 0.015
    absorbed_W = incident_mW * 1e-3 * absorbed_fraction
    steady_rise_K = absorbed_W / g_W_K
    width_s = 0.0003
    width_ms = width_s * 1e3
    scenario = Scenario(substrate_abs=0.06, conductance_multiplier=1, tau_us=tau_s * 1e6,
                        k_mose2=59, k_graphene=2000, g_W_K=g_W_K, c_J_K=c_J_K,
                        absorbed_fraction=absorbed_fraction, nominal=True)

    # Integrate the ODE directly in seconds. End a step exactly at switch-off,
    # so no step smears the discontinuity between the two constant sources.
    times_s = [0.0]
    numerical_K = [0.0]
    steps = 1000
    for duration_s, source_W in [(width_s, absorbed_W), (4 * tau_s, 0.0)]:
        start_s = times_s[-1]
        step_s = duration_s / steps
        for i in range(1, steps + 1):
            rise_K = numerical_K[-1]
            midpoint_K = rise_K + 0.5 * step_s * (source_W - g_W_K * rise_K) / c_J_K
            numerical_K.append(rise_K + step_s * (source_W - g_W_K * midpoint_K) / c_J_K)
            times_s.append(start_s + i * step_s)
    analytic_K = temperature_rise(np.array(times_s) * 1e3, width_ms, incident_mW, scenario)
    ode_error_K = float(np.max(np.abs(analytic_K - numerical_K)))
    _check_error("Rectangular-pulse ODE integration (K)", ode_error_K, 1e-3)

    # The absorbed energy equals heat conducted out plus the heat still stored
    # at a finite end time. Use trapezoidal integration on a finer time mesh.
    on_s = np.linspace(0, width_s, 8193)
    off_s = np.linspace(width_s, width_s + 4 * tau_s, 8193)
    energy_times_s = np.r_[on_s, off_s[1:]]
    rise_K = temperature_rise(energy_times_s * 1e3, width_ms, incident_mW, scenario)
    interval_mean_K = 0.5 * (rise_K[:-1] + rise_K[1:])
    conducted_J = float(g_W_K * np.sum(interval_mean_K * np.diff(energy_times_s)))
    stored_J = float(c_J_K * rise_K[-1])
    absorbed_J = absorbed_W * width_s
    balance_error = (conducted_J + stored_J - absorbed_J) / absorbed_J
    _check_error("Integrated pulse energy closure (fraction)", balance_error, 1e-7)

    radius, waist = 1.25, 3.7
    circular = gaussian_overlap(radius, waist, waist)
    circular_expected = -math.expm1(-2 * (radius / waist)**2)
    _check_error("Circular Gaussian disk integral", circular - circular_expected, 1e-12)
    full_beam = gaussian_overlap(100, 5.2, 3.7)
    _check_error("Large-aperture Gaussian normalization", full_beam - 1, 1e-12)

    baseline_K = 298.0
    zero, _, _ = run_case("mose2", "zero", 0.0, width_ms, [scenario], baseline_K)
    zero_error_K = float(np.max(np.abs(zero["temp_nominal_K"] - baseline_K)))
    _check_error("Zero-power bath temperature (K)", zero_error_K, 0.0)
    long_ms = 50 * tau_s * 1e3
    cw_rise_K = float(temperature_rise(long_ms, long_ms, incident_mW, scenario))
    _check_error("Long-pulse CW equilibrium (K)", cw_rise_K - steady_rise_K, 1e-10)

    return {
        "ode_max_abs_error_K": ode_error_K,
        "input_absorbed_energy_J": absorbed_J,
        "conducted_energy_J": conducted_J,
        "remaining_stored_energy_J": stored_J,
        "energy_balance_relative_error": balance_error,
        "circular_gaussian_fraction": circular,
        "circular_gaussian_exact_fraction": circular_expected,
        "large_aperture_gaussian_fraction": full_beam,
        "zero_power_max_error_K": zero_error_K,
        "long_pulse_rise_K": cw_rise_K,
        "cw_equilibrium_rise_K": steady_rise_K,
    }


if __name__ == "__main__":
    print(json.dumps(run_physics_checks(), indent=2))
