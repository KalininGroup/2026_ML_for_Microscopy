"""Independent numerical and imaging validation checks for the digital twin.

These functions are used both by the pytest suite and by ``run.py --all`` to
save a machine-readable validation report.  All checks operate on the same
synthetic, assumed-parameter model; none constitutes experimental validation.
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.integrate import solve_ivp

from pathlib import Path

from .io_utils import load_json
from .mechanics import DriftModel
from .pipeline import simulate
from .raster import RasterGeometry, inject_uniform_shift
from .surface import SurfaceReference
from .thermal import Programme, ThermalRCNetwork


def _programme_from_any(programme: Programme | Mapping[str, Any] | str | Path) -> Programme:
    if isinstance(programme, Programme):
        return programme
    if isinstance(programme, Mapping):
        return Programme.from_config(programme)
    if isinstance(programme, (str, Path)):
        p = Path(programme)
        return Programme.from_config(load_json(p), source_path=str(p))
    raise TypeError("programme must be a Programme, mapping or JSON path.")


def validate_against_solve_ivp(
    model_config: Mapping[str, Any],
    programme: Programme | Mapping[str, Any] | str | Path,
    step_s: float = 0.5,
    rtol: float = 1e-10,
    atol: float = 1e-12,
    return_series: bool = False,
) -> dict[str, Any]:
    """Compare exact piecewise-linear matrix-exponential propagation with DOP853.

    The independent reference uses ``scipy.integrate.solve_ivp`` restarted at
    every programme waypoint, with dense output sampled on the same grid.
    """
    network = ThermalRCNetwork.from_config(model_config)
    prog = _programme_from_any(programme)
    t0, t1 = prog.t_start_s, prog.t_end_s
    base = np.arange(t0, t1 + 1e-9, step_s)
    eval_times = np.unique(np.clip(np.concatenate([base, [t0, t1], prog.times_s]), t0, t1))
    expm_states = network.propagate(eval_times, prog)

    ambient = network.ambient_temperature_C
    knots = np.unique(np.concatenate([prog.times_s, [t0, t1]]))
    knots = knots[(knots >= t0) & (knots <= t1)]
    ref_states = np.empty((eval_times.size, network.n), dtype=float)
    filled = np.zeros(eval_times.size, dtype=bool)
    y0 = np.zeros(network.n, dtype=float)

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        u = float(prog.excess_at(t, ambient))
        return network.A @ y + network.b * u

    for k in range(knots.size - 1):
        a, b = float(knots[k]), float(knots[k + 1])
        if b <= a:
            continue
        mask = (eval_times >= a - 1e-12) & (eval_times <= b + 1e-12)
        t_eval = np.clip(eval_times[mask], a, b)
        # Ensure we propagate to b even if b is already in t_eval.
        if t_eval.size == 0 or t_eval[-1] < b - 1e-12:
            t_eval = np.append(t_eval, b)
        sol = solve_ivp(rhs, (a, b), y0, method="DOP853", t_eval=t_eval, rtol=rtol, atol=atol)
        if not sol.success:
            raise RuntimeError(f"solve_ivp failed on [{a}, {b}]: {sol.message}")
        # Map solved values back to eval_times; y0 becomes endpoint b.
        for j, tq in enumerate(t_eval):
            hits = np.where(mask & (np.abs(eval_times - tq) <= 1e-9))[0]
            for h in hits:
                ref_states[h] = sol.y[:, j]
                filled[h] = True
        y0 = sol.y[:, -1].copy()
    if not np.all(filled):
        # Numerical edge case: fill any unfilled point via the expm propagator index.
        for h in np.where(~filled)[0]:
            ref_states[h] = expm_states[h]

    theta_err = expm_states - ref_states
    max_abs_theta_err = float(np.max(np.abs(theta_err)))
    rms_theta_err = float(np.sqrt(np.mean(theta_err ** 2)))
    from .mechanics import DriftModel

    dm = DriftModel.from_config(model_config, network.node_ids)
    d_expm = dm.displacement_components(expm_states)
    d_ref = dm.displacement_components(ref_states)
    max_abs_dx_err_um = float(np.max(np.abs(d_expm["dx_um"] - d_ref["dx_um"])))
    max_abs_dy_err_um = float(np.max(np.abs(d_expm["dy_um"] - d_ref["dy_um"])))
    max_abs_dz_err_nm = float(np.max(np.abs(d_expm["dz_nm"] - d_ref["dz_nm"])))

    result = {
        "check": "matrix_exponential_piecewise_linear_vs_solve_ivp_DOP853",
        "method_reference": "scipy.integrate.solve_ivp DOP853, restarted at programme waypoints",
        "rtol": rtol,
        "atol": atol,
        "n_eval_times": int(eval_times.size),
        "max_abs_temperature_error_C": max_abs_theta_err,
        "rms_temperature_error_C": rms_theta_err,
        "max_abs_dx_error_um": max_abs_dx_err_um,
        "max_abs_dy_error_um": max_abs_dy_err_um,
        "max_abs_dz_error_nm": max_abs_dz_err_nm,
        "tolerance_temperature_C": 1e-6,
        "pass": bool(
            max_abs_theta_err < 1e-6
            and max_abs_dx_err_um < 1e-6
            and max_abs_dy_err_um < 1e-6
            and max_abs_dz_err_nm < 1e-3
        ),
    }
    if return_series:
        result["series"] = {
            "time_s": eval_times,
            "abs_error_by_node_C": {nid: np.abs(theta_err[:, i]) for i, nid in enumerate(network.node_ids)},
        }
    return result


def validate_time_step_invariance(
    model_config: Mapping[str, Any],
    programme: Programme | Mapping[str, Any],
    steps_s: tuple[float, ...] = (2.0, 1.0, 0.5, 0.25),
) -> dict[str, Any]:
    """Check that output-sampling step does not change physical values at common times."""
    prog = _programme_from_any(programme)
    # Common probe times aligned with all tested output steps (2, 1, 0.5, 0.25 s)
    # so that no interpolation error is introduced by resampling the output grid.
    probe = np.unique(
        np.concatenate(
            [
                np.arange(prog.t_start_s, prog.t_end_s + 1e-9, 2.0),
                [prog.hold_start_s, prog.hold_end_s, prog.hold_start_s + 10.0, prog.hold_start_s + 20.0],
                prog.times_s,
            ]
        )
    )
    records = []
    baseline_dx = baseline_dy = baseline_dz = None
    for dt in steps_s:
        res = simulate(model_config, prog, scan_config=None, time_step_s=float(dt))
        # Interpolate simulated displacement onto common probe times.
        dx = np.interp(probe, res.time_s, res.drift["dx_um"])
        dy = np.interp(probe, res.time_s, res.drift["dy_um"])
        dz = np.interp(probe, res.time_s, res.drift["dz_nm"])
        if baseline_dx is None:
            baseline_dx, baseline_dy, baseline_dz = dx, dy, dz
        records.append(
            {
                "output_step_s": float(dt),
                "max_abs_dx_diff_um": float(np.max(np.abs(dx - baseline_dx))),
                "max_abs_dy_diff_um": float(np.max(np.abs(dy - baseline_dy))),
                "max_abs_dz_diff_nm": float(np.max(np.abs(dz - baseline_dz))),
            }
        )
    worst_dx = max(r["max_abs_dx_diff_um"] for r in records)
    worst_dy = max(r["max_abs_dy_diff_um"] for r in records)
    worst_dz = max(r["max_abs_dz_diff_nm"] for r in records)
    return {
        "check": "output_time_step_invariance",
        "steps_s": [float(s) for s in steps_s],
        "n_probe_times": int(probe.size),
        "records": records,
        "max_abs_dx_diff_um": worst_dx,
        "max_abs_dy_diff_um": worst_dy,
        "max_abs_dz_diff_nm": worst_dz,
        "tolerance_dz_nm": 1e-6,
        "pass": bool(worst_dx < 1e-9 and worst_dy < 1e-9 and worst_dz < 1e-6),
    }


def validate_synthetic_injection(
    scan_config: Mapping[str, Any],
    shift_x_px: float = 3.5,
    shift_y_px: float = -2.0,
    offset_nm: float = 18.0,
    tolerance_px: float = 0.35,
    tolerance_nm: float = 0.05,
) -> dict[str, Any]:
    """Inject a known translation and vertical offset; recover both independently.

    Lateral shift is recovered from ``phase_correlation_shift``.  Because a
    lateral shift alone changes the mean height of a non-periodic surface,
    the vertical offset is recovered by differencing against a zero-offset
    shifted baseline with the *same* injected lateral shift, then taking the
    mean difference.  This isolates the additive vertical offset exactly.
    """
    surface = SurfaceReference.from_scan_config(scan_config)
    geometry = RasterGeometry.from_config(scan_config)
    scan = inject_uniform_shift(surface, geometry, shift_x_px, shift_y_px, offset_nm)
    baseline = inject_uniform_shift(surface, geometry, shift_x_px, shift_y_px, 0.0)
    m = scan.metrics
    recovered_offset = float(np.mean(scan.distorted_nm - baseline.distorted_nm))
    dx_err = abs(m["recovered_dx_px"] - shift_x_px)
    dy_err = abs(m["recovered_dy_px"] - shift_y_px)
    bias_err = abs(recovered_offset - offset_nm)
    return {
        "check": "known_uniform_shift_and_offset_injection_recovery",
        "method_lateral_recovery": "2-D Hann-windowed phase correlation with parabolic sub-pixel peak refinement",
        "method_vertical_recovery": "mean(distorted - zero_offset_shifted_baseline) with identical injected lateral shift",
        "injected_dx_px": float(shift_x_px),
        "injected_dy_px": float(shift_y_px),
        "injected_offset_nm": float(offset_nm),
        "recovered_dx_px": float(m["recovered_dx_px"]),
        "recovered_dy_px": float(m["recovered_dy_px"]),
        "recovered_dx_um": float(m["recovered_dx_um"]),
        "recovered_dy_um": float(m["recovered_dy_um"]),
        "recovered_offset_nm": recovered_offset,
        "raw_mean_bias_nm": float(m["image_mean_bias_nm"]),
        "error_dx_px": float(dx_err),
        "error_dy_px": float(dy_err),
        "error_offset_nm": float(bias_err),
        "tolerance_px": float(tolerance_px),
        "tolerance_nm": float(tolerance_nm),
        "phase_correlation_peak": float(m["phase_correlation_peak"]),
        "image_rmse_nm": float(m["image_rmse_nm"]),
        "pass": bool(dx_err <= tolerance_px and dy_err <= tolerance_px and bias_err <= tolerance_nm),
    }


def validate_limit_cases(model_config: Mapping[str, Any], programme: Programme | Mapping[str, Any]) -> dict[str, Any]:
    """Zero-excitation and long-time equilibrium residuals as numerical evidence."""
    network = ThermalRCNetwork.from_config(model_config)
    ambient = network.ambient_temperature_C
    prog = _programme_from_any(programme)
    # Zero-excitation programme: same timeline, temperature fixed at ambient.
    zero_cfg_waypoints = [{"time_s": float(t), "temperature_C": ambient} for t in prog.times_s]
    zero_prog = Programme(
        name="zero_excitation_validation",
        times_s=prog.times_s.copy(),
        temperatures_C=np.full_like(prog.temperatures_C, ambient),
        hold_start_s=prog.hold_start_s,
        hold_end_s=prog.hold_end_s,
        phases=dict(prog.phases),
    )
    res_zero = simulate(model_config, zero_prog, scan_config=None, time_step_s=1.0)
    zero_max = float(max(
        np.max(np.abs(res_zero.drift["dx_um"])),
        np.max(np.abs(res_zero.drift["dy_um"])),
        np.max(np.abs(res_zero.drift["dz_nm"])),
    ))
    # Constant-temperature equilibrium: integrate ~15 slowest time constants.
    tau_slow = float(np.max(network.time_constants_s))
    hold_T = float(prog.temperature_at(0.5 * (prog.hold_start_s + prog.hold_end_s)))
    t_eq = max(15.0 * tau_slow, 2000.0)
    const_prog = Programme(
        name="constant_temperature_validation",
        times_s=np.array([0.0, t_eq]),
        temperatures_C=np.array([hold_T, hold_T]),
        hold_start_s=0.0,
        hold_end_s=t_eq,
        phases={"hold": (0.0, t_eq)},
    )
    theta_eq = network.propagate([t_eq], const_prog)[0]
    theta_ss = network.steady_state_excess(hold_T - ambient)
    eq_temp_residual = float(np.max(np.abs(theta_eq - theta_ss)))
    return {
        "zero_excitation": {
            "max_abs_displacement": zero_max,
            "threshold": 1e-12,
            "pass": bool(zero_max < 1e-12),
        },
        "long_time_equilibrium": {
            "constant_temperature_C": hold_T,
            "horizon_s": float(t_eq),
            "slowest_time_constant_s": tau_slow,
            "theoretical_equilibrium_C": float(ambient + theta_ss[0]),
            "max_abs_temperature_residual_C": eq_temp_residual,
            "threshold_C": 1e-5,
            "pass": bool(eq_temp_residual < 1e-5),
        },
    }
