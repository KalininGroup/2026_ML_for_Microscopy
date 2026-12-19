"""Core simulation pipeline: thermal states, drift, virtual sensors and raster scans.

Public API
----------
``simulate(model_config, programme, scan_config=None, ...)``
    Run the coupled RC thermal network, thermomechanical mapping, virtual
    sensors and (optionally) one distorted raster scan.

``run_sweeps(model_config, sw_config, config_dir, ...)``
    Run the heating-rate and hold-duration sweeps declared in
    ``configs/sweeps.json``.

This module is scientific code only; plotting lives in ``plotting.py`` and
orchestration in ``runner.py``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .io_utils import load_json
from .mechanics import DriftModel
from .raster import RasterGeometry, ScanData, build_scan
from .surface import SurfaceReference
from .thermal import Programme, SensorBank, ThermalRCNetwork

STATUS = "SYNTHETIC_DIGITAL_TWIN__ASSUMED_PARAMETERS__NO_EXPERIMENTAL_CALIBRATION"


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------
def _as_mapping(obj: Mapping[str, Any] | str | Path, what: str) -> tuple[dict[str, Any], str | None, dict[str, Any]]:
    """Return (mapping, source_path, file_info).  Accepts dict or JSON path."""
    if isinstance(obj, Mapping):
        return dict(obj), None, {}
    if isinstance(obj, (str, Path)):
        p = Path(obj)
        return load_json(p), str(p), {"path": str(p), "name": p.name}
    raise TypeError(f"{what} must be a mapping, a Programme, or a path to a JSON file.")


def _programme_from(obj: Programme | Mapping[str, Any] | str | Path) -> tuple[Programme, str | None]:
    if isinstance(obj, Programme):
        return obj, obj.source_path
    cfg, src, _ = _as_mapping(obj, "programme")
    return Programme.from_config(cfg, source_path=src), src


# ---------------------------------------------------------------------------
# Simulation result container
# ---------------------------------------------------------------------------
@dataclass
class SimulationResult:
    label: str
    model_config: dict[str, Any]
    programme_config: dict[str, Any]
    programme: Programme
    scan_config: dict[str, Any] | None
    geometry: RasterGeometry | None
    network: ThermalRCNetwork
    drift_model: DriftModel
    sensor_bank: SensorBank
    time_s: np.ndarray
    T_programme_C: np.ndarray
    theta: dict[str, np.ndarray]
    theta_dot: dict[str, np.ndarray]
    T_nodes_C: dict[str, np.ndarray]
    drift: dict[str, np.ndarray]
    rates: dict[str, np.ndarray]
    sensors: dict[str, Any]
    scan: ScanData | None
    summary: dict[str, Any] = field(default_factory=dict)
    source_paths: dict[str, str | None] = field(default_factory=dict)

    def timeseries_rows(self) -> list[dict[str, Any]]:
        """Row-major time-series table (one row per output time)."""
        cols: dict[str, np.ndarray] = {
            "time_s": self.time_s,
            "T_programme_C": self.T_programme_C,
            "dx_um": self.drift["dx_um"],
            "dy_um": self.drift["dy_um"],
            "dz_nm": self.drift["dz_nm"],
            "dx_dot_um_per_s": self.rates["dx_dot_um_per_s"],
            "dy_dot_um_per_s": self.rates["dy_dot_um_per_s"],
            "dz_dot_nm_per_s": self.rates["dz_dot_nm_per_s"],
        }
        for nid in self.network.node_ids:
            cols[f"T_{nid}_C"] = self.T_nodes_C[nid]
            cols[f"theta_{nid}_K"] = self.theta[nid]
        keys = list(cols.keys())
        return [{k: float(v[i]) for k, v in cols.items()} for i in range(self.time_s.size)]

    def sensor_long_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        times = self.sensors["time_s"]
        for ch in self.sensors["channels"]:
            for i, t in enumerate(times):
                rows.append(
                    {
                        "sensor_id": ch["id"],
                        "label": ch["label"],
                        "placement": ch["placement"],
                        "time_s": float(t),
                        "temperature_model_C": float(ch["temperature_model_C"][i]),
                        "noise_C": float(ch["noise_C"][i]),
                        "temperature_observed_C": float(ch["temperature_observed_C"][i]),
                        "noise_sigma_C": float(ch["noise_sigma_C"]),
                        "noise_ar1_rho": float(ch["noise_ar1_rho"]),
                        "seed": int(ch["seed"]),
                    }
                )
        return rows


# ---------------------------------------------------------------------------
# Summary metrics
# ---------------------------------------------------------------------------
def _idx(time_s: np.ndarray, t: float) -> int:
    return int(np.argmin(np.abs(time_s - t)))


def _axis_summary(name: str, values: np.ndarray, rate: np.ndarray, times: np.ndarray,
                  hold_start: float, hold_end: float, unit: str) -> dict[str, float]:
    """Peak, hold and plateau-continuation metrics for one drift axis."""
    i0 = int(np.argmax(np.abs(values)))
    imax = int(np.argmax(values))
    imin = int(np.argmin(values))
    ir0 = int(np.argmax(np.abs(rate)))
    ih0 = _idx(times, hold_start)
    ih1 = _idx(times, hold_end)
    ih10 = _idx(times, min(hold_start + 10.0, hold_end))
    r_hold = rate[(times >= hold_start - 1e-9) & (times <= hold_end + 1e-9)]
    prefix = f"{name}"
    return {
        f"{prefix}_initial_{unit}": float(values[0]),
        f"{prefix}_final_{unit}": float(values[-1]),
        f"{prefix}_min_{unit}": float(values[imin]),
        f"{prefix}_max_{unit}": float(values[imax]),
        f"{prefix}_time_of_min_s": float(times[imin]),
        f"{prefix}_time_of_max_s": float(times[imax]),
        f"{prefix}_peak_abs_{unit}": float(abs(values[i0])),
        f"{prefix}_signed_at_peak_abs_{unit}": float(values[i0]),
        f"{prefix}_time_of_peak_abs_s": float(times[i0]),
        f"{prefix}_rate_min_{unit}_per_s": float(np.min(rate)),
        f"{prefix}_rate_max_{unit}_per_s": float(np.max(rate)),
        f"{prefix}_rate_peak_abs_{unit}_per_s": float(abs(rate[ir0])),
        f"{prefix}_rate_signed_at_peak_abs_{unit}_per_s": float(rate[ir0]),
        f"{prefix}_time_of_peak_rate_s": float(times[ir0]),
        f"{prefix}_hold_start_{unit}": float(values[ih0]),
        f"{prefix}_hold_end_{unit}": float(values[ih1]),
        f"{prefix}_change_during_hold_{unit}": float(values[ih1] - values[ih0]),
        f"{prefix}_rate_hold_start_{unit}_per_s": float(rate[ih0]),
        f"{prefix}_rate_hold_start_plus_10s_{unit}_per_s": float(rate[ih10]),
        f"{prefix}_rate_hold_end_{unit}_per_s": float(rate[ih1]),
        f"{prefix}_hold_peak_abs_rate_{unit}_per_s": float(np.max(np.abs(r_hold))),
        f"{prefix}_hold_abs_change_{unit}": float(abs(values[ih1] - values[ih0])),
    }


def summarize_simulation(
    network: ThermalRCNetwork,
    drift_model: DriftModel,
    programme: Programme,
    time_s: np.ndarray,
    theta: np.ndarray,
    theta_dot: np.ndarray,
    drift: Mapping[str, np.ndarray],
    rates: Mapping[str, np.ndarray],
    sensors: Mapping[str, Any],
    scan: ScanData | None,
    geometry: RasterGeometry | None,
    sensor_bank: SensorBank,
) -> dict[str, Any]:
    """Compute all scalar summary metrics from a completed simulation."""
    hs, he = programme.hold_start_s, programme.hold_end_s
    idx = network.index
    T_nodes = {nid: network.ambient_temperature_C + theta[:, idx[nid]] for nid in network.node_ids}
    T_hold = float(programme.temperature_at(0.5 * (hs + he)))
    T_ss_hold = network.equilibrium_temperature_C(T_hold)
    i_hs, i_he, i_h10, i_h20, i_end = (
        _idx(time_s, hs),
        _idx(time_s, he),
        _idx(time_s, min(hs + 10.0, he)),
        _idx(time_s, min(hs + 20.0, he)),
        len(time_s) - 1,
    )
    step = T_hold - network.ambient_temperature_C
    if abs(step) <= 1e-12:
        step = 1e-12  # zero-excitation limit: report zero fractions instead of NaN/Inf
    eq_step = T_ss_hold - network.ambient_temperature_C

    thermal: dict[str, Any] = {
        "ambient_temperature_C": network.ambient_temperature_C,
        "programme_hold_temperature_C": T_hold,
        "equilibrium_temperature_at_hold_C": T_ss_hold,
        "time_constants_s": [float(v) for v in network.time_constants_s],
        "slowest_time_constant_s": float(np.max(network.time_constants_s)),
        "stage_fraction_of_step_at_hold_start": float((T_nodes["stage"][i_hs] - network.ambient_temperature_C) / step),
        "stage_fraction_of_step_at_hold_plus_10s": float((T_nodes["stage"][i_h10] - network.ambient_temperature_C) / step),
        "stage_fraction_of_step_at_hold_plus_20s": float((T_nodes["stage"][i_h20] - network.ambient_temperature_C) / step),
        "holder_fraction_of_step_at_hold_start": float((T_nodes["holder"][i_hs] - network.ambient_temperature_C) / step),
        "holder_fraction_of_step_at_hold_end": float((T_nodes["holder"][i_he] - network.ambient_temperature_C) / step),
        "holder_thermal_completion_at_hold_end": float(
            (T_nodes["holder"][i_he] - T_nodes["holder"][i_hs]) / (T_ss_hold - T_nodes["holder"][i_hs])
        )
        if abs(T_ss_hold - T_nodes["holder"][i_hs]) > 1e-12
        else 1.0,
        "holder_fraction_of_equilibrium_at_hold_end": float(
            (T_nodes["holder"][i_he] - network.ambient_temperature_C) / eq_step
        )
        if abs(eq_step) > 1e-12
        else 0.0,
    }
    for nid in network.node_ids:
        thermal[f"T_{nid}_hold_start_C"] = float(T_nodes[nid][i_hs])
        thermal[f"T_{nid}_hold_plus_10s_C"] = float(T_nodes[nid][i_h10])
        thermal[f"T_{nid}_hold_plus_20s_C"] = float(T_nodes[nid][i_h20])
        thermal[f"T_{nid}_hold_end_C"] = float(T_nodes[nid][i_he])
        thermal[f"T_{nid}_final_C"] = float(T_nodes[nid][i_end])

    drift_sum: dict[str, float] = {}
    drift_sum.update(_axis_summary("dx", drift["dx_um"], rates["dx_dot_um_per_s"], time_s, hs, he, "um"))
    drift_sum.update(_axis_summary("dy", drift["dy_um"], rates["dy_dot_um_per_s"], time_s, hs, he, "um"))
    drift_sum.update(_axis_summary("dz", drift["dz_nm"], rates["dz_dot_nm_per_s"], time_s, hs, he, "nm"))

    lat_speed = np.hypot(rates["dx_dot_um_per_s"], rates["dy_dot_um_per_s"])
    i_lat = int(np.argmax(lat_speed))
    drift_sum["peak_lateral_speed_um_per_s"] = float(lat_speed[i_lat])
    drift_sum["time_of_peak_lateral_speed_s"] = float(time_s[i_lat])
    in_hold = (time_s >= hs - 1e-9) & (time_s <= he + 1e-9)
    drift_sum["hold_peak_lateral_speed_um_per_s"] = float(np.max(lat_speed[in_hold]))
    i_h20 = _idx(time_s, min(hs + 20.0, he))
    drift_sum["dx_rate_hold_start_plus_20s_um_per_s"] = float(rates["dx_dot_um_per_s"][i_h20])
    drift_sum["dy_rate_hold_start_plus_20s_um_per_s"] = float(rates["dy_dot_um_per_s"][i_h20])
    drift_sum["dz_rate_hold_start_plus_20s_nm_per_s"] = float(rates["dz_dot_nm_per_s"][i_h20])
    drift_sum["hold_duration_s"] = float(he - hs)
    drift_sum["hold_start_s"] = float(hs)
    drift_sum["hold_end_s"] = float(he)

    sensor_summary = []
    for ch in sensors["channels"]:
        n = ch["noise_C"]
        sensor_summary.append(
            {
                "id": ch["id"],
                "label": ch["label"],
                "noise_sigma_C": float(ch["noise_sigma_C"]),
                "noise_ar1_rho": float(ch["noise_ar1_rho"]),
                "realized_noise_mean_C": float(np.mean(n)),
                "realized_noise_std_C": float(np.std(n)),
                "max_abs_noise_C": float(np.max(np.abs(n))),
                "observed_min_C": float(np.min(ch["temperature_observed_C"])),
                "observed_max_C": float(np.max(ch["temperature_observed_C"])),
            }
        )

    summary: dict[str, Any] = {
        "status": STATUS,
        "programme": {
            "name": programme.name,
            "description": programme.description,
            "t_start_s": programme.t_start_s,
            "t_end_s": programme.t_end_s,
            "hold_start_s": hs,
            "hold_end_s": he,
            "hold_duration_s": programme.hold_duration_s,
            "phases": [{"name": k, "start_s": v[0], "end_s": v[1]} for k, v in programme.phases.items()],
            "hold_temperature_C": T_hold,
            "source_path": programme.source_path,
        },
        "model": {
            "status": drift_model.status,
            "node_ids": list(network.node_ids),
            "capacitance_J_per_K": [float(v) for v in network.capacitance_J_per_K],
            "conductances_W_per_K": {k: float(v) for k, v in network.conductance_W_per_K.items()},
            "drive_conductance_W_per_K": float(network.drive_G),
            "ambient_leak_W_per_K": float(network.ambient_leak_G),
            "thermomechanical_coefficients_um_per_K": {
                axis: {n: float(drift_model.coeff_um_per_K[i, j]) for j, n in enumerate(network.node_ids)}
                for i, axis in enumerate(("x", "y", "z"))
            },
            "sensor_bank": sensor_bank.as_dict(),
        },
        "thermal": thermal,
        "drift": drift_sum,
        "sensors": sensor_summary,
        "scan": scan.metadata() if scan is not None and geometry is not None else None,
    }
    return summary


# ---------------------------------------------------------------------------
# Main simulate()
# ---------------------------------------------------------------------------
def simulate(
    model_config: Mapping[str, Any] | str | Path,
    programme: Programme | Mapping[str, Any] | str | Path,
    scan_config: Mapping[str, Any] | str | Path | None = None,
    scan_start_s: float | None = None,
    time_step_s: float | None = None,
    label: str | None = None,
    _surface_cache: dict[str, SurfaceReference] | None = None,
) -> SimulationResult:
    """Run the thermal-drift digital twin.

    Parameters
    ----------
    model_config:
        Model parameters (dict or path to ``configs/model.json``).  Contains
        RC parameters, thermomechanical coefficients and sensor definitions.
    programme:
        Heating programme (``Programme``, dict, or path to a JSON file in
        ``configs/programmes``).  Kept separate from model parameters.
    scan_config:
        Optional raster-scan and reference-surface configuration (dict/path).
    scan_start_s:
        Optional override of the scan start time (useful for sweeps/held-out).
    time_step_s:
        Output time step for CSV/figures.  The underlying propagation is exact
        for the piecewise-linear programme, so this only controls sampling.
    """
    model_cfg, model_src, _ = _as_mapping(model_config, "model_config")
    prog, prog_src = _programme_from(programme)
    network = ThermalRCNetwork.from_config(model_cfg)
    drift_model = DriftModel.from_config(model_cfg, network.node_ids)
    sensor_bank = SensorBank.from_config(model_cfg, network.node_ids, network.ambient_temperature_C)
    if time_step_s is None:
        time_step_s = float(model_cfg.get("simulation", {}).get("output_time_step_s", 0.5))
    if time_step_s <= 0:
        raise ValueError("time_step_s must be positive.")

    scan_cfg: dict[str, Any] | None = None
    scan_src: str | None = None
    geometry: RasterGeometry | None = None
    surface: SurfaceReference | None = None
    if scan_config is not None:
        scan_cfg, scan_src, _ = _as_mapping(scan_config, "scan_config")
        geometry = RasterGeometry.from_config(scan_cfg, scan_start_s=scan_start_s)
        if geometry.t_start_s < prog.t_start_s - 1e-9:
            raise ValueError(
                f"Scan start {geometry.t_start_s} s precedes programme start {prog.t_start_s} s."
            )
        cache_key = json.dumps(
            {
                "surface": scan_cfg.get("surface", {}),
                "grid": {
                    "fov_x_um": geometry.fov_x_um,
                    "fov_y_um": geometry.fov_y_um,
                },
            },
            sort_keys=True,
        )
        if _surface_cache is not None and cache_key in _surface_cache:
            surface = _surface_cache[cache_key]
        else:
            surface = SurfaceReference.from_scan_config(scan_cfg)
            if _surface_cache is not None:
                _surface_cache[cache_key] = surface

    t_start = prog.t_start_s
    t_horizon = prog.t_end_s
    if geometry is not None:
        t_horizon = max(t_horizon, geometry.t_end_s)
    n_grid = int(np.floor((t_horizon - t_start) / time_step_s + 1e-9)) + 1
    base = t_start + np.arange(n_grid, dtype=float) * time_step_s
    extras = [t_horizon, *prog.times_s]
    hs, he = prog.hold_start_s, prog.hold_end_s
    extras.extend([hs, he, hs + 10.0, hs + 20.0, he - 10.0])
    if geometry is not None:
        extras.extend([geometry.t_start_s, geometry.t_end_s])
        # Ensure the scan start/end are represented even if scan is outside programme.
    extras = [float(v) for v in extras if t_start - 1e-9 <= v <= t_horizon + 1e-9]
    times = np.unique(np.clip(np.concatenate([base, np.asarray(extras, dtype=float)]), t_start, t_horizon))

    theta_arr = network.propagate(times, prog)
    u_arr = prog.excess_at(times, network.ambient_temperature_C)
    theta_dot_arr = network.derivative(theta_arr, u_arr)
    drift_arr = drift_model.displacement_components(theta_arr)
    rates_arr = drift_model.rate_components(theta_dot_arr)
    theta = {nid: theta_arr[:, i] for i, nid in enumerate(network.node_ids)}
    theta_dot = {nid: theta_dot_arr[:, i] for i, nid in enumerate(network.node_ids)}
    T_nodes = {nid: network.ambient_temperature_C + theta_arr[:, i] for i, nid in enumerate(network.node_ids)}

    # Virtual sensors on their own sampling clock.
    t_sens = sensor_bank.sampling_times(t_start, t_horizon)
    theta_sens = network.propagate(t_sens, prog)
    sensors = sensor_bank.simulate(t_sens, theta_sens)

    # Raster scan.
    scan: ScanData | None = None
    if geometry is not None and surface is not None:
        pix_times = geometry.t_pixel_s
        theta_pix = network.propagate(pix_times.ravel(), prog).reshape(geometry.ny, geometry.nx, network.n)
        d_pix = drift_model.displacement_components(theta_pix)
        scan = build_scan(surface, geometry, d_pix["dx_um"], d_pix["dy_um"], d_pix["dz_nm"])

    summary = summarize_simulation(
        network, drift_model, prog, times, theta_arr, theta_dot_arr, drift_arr, rates_arr,
        sensors, scan, geometry, sensor_bank,
    )
    summary["scan_start_s"] = None if geometry is None else float(geometry.t_start_s)
    summary["scan_end_s"] = None if geometry is None else float(geometry.t_end_s)

    lbl = label or prog.name
    return SimulationResult(
        label=lbl,
        model_config=model_cfg,
        programme_config={},
        programme=prog,
        scan_config=scan_cfg,
        geometry=geometry,
        network=network,
        drift_model=drift_model,
        sensor_bank=sensor_bank,
        time_s=times,
        T_programme_C=u_arr + network.ambient_temperature_C,
        theta=theta,
        theta_dot=theta_dot,
        T_nodes_C=T_nodes,
        drift=drift_arr,
        rates=rates_arr,
        sensors=sensors,
        scan=scan,
        summary=summary,
        source_paths={"model_config": model_src, "programme": prog_src, "scan_config": scan_src},
    )


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------
SWEEP_METRIC_COLUMNS: tuple[str, ...] = (
    "sweep_group",
    "condition_label",
    "parameter_name",
    "parameter_value",
    "parameter_unit",
    "programme_name",
    "programme_file",
    "heating_rate_C_per_min",
    "hold_duration_s",
    "hold_temperature_C",
    "scan_start_s",
    "scan_end_s",
    "dx_peak_abs_um",
    "dy_peak_abs_um",
    "dz_peak_abs_nm",
    "dx_final_um",
    "dy_final_um",
    "dz_final_nm",
    "dx_hold_start_um",
    "dx_hold_end_um",
    "dx_change_during_hold_um",
    "dy_change_during_hold_um",
    "dz_hold_start_nm",
    "dz_hold_end_nm",
    "dz_change_during_hold_nm",
    "dx_rate_hold_start_um_per_s",
    "dy_rate_hold_start_um_per_s",
    "dz_rate_hold_start_nm_per_s",
    "dz_rate_hold_start_plus_10s_nm_per_s",
    "dz_rate_hold_end_nm_per_s",
    "peak_lateral_speed_um_per_s",
    "holder_thermal_completion_at_hold_end",
    "applied_mean_dx_um",
    "applied_mean_dy_um",
    "applied_mean_dz_nm",
    "applied_peak_abs_dx_um",
    "applied_peak_abs_dy_um",
    "applied_peak_abs_dz_nm",
    "image_rmse_nm",
    "image_nrmse_std",
    "image_mean_bias_nm",
    "recovered_dx_px",
    "recovered_dy_px",
    "recovered_dx_um",
    "recovered_dy_um",
    "phase_correlation_peak",
    "phase_shift_dx_error_px",
    "phase_shift_dy_error_px",
)


def _programme_rate_C_per_min(programme: Programme) -> float:
    """Heating rate of the declared 'heat' phase (C/min), else first ramp."""
    if "heat" in programme.phases:
        a, b = programme.phases["heat"]
    else:
        a, b = programme.times_s[0], programme.times_s[1]
    T = programme.temperature_at(np.array([a, b]))
    return float((T[1] - T[0]) / (b - a) * 60.0)


def run_sweeps(
    model_config: Mapping[str, Any],
    sweeps_config: Mapping[str, Any],
    project_dir: str | Path,
    scan_config: Mapping[str, Any],
    surface_cache: dict[str, SurfaceReference] | None = None,
) -> dict[str, Any]:
    """Execute sweeps declared in ``sweeps_config``.

    Returns ``{"metrics": {group: rows}, "curves": [long rows], "results": ...}``.
    """
    project = Path(project_dir)
    cache = surface_cache if surface_cache is not None else {}
    metrics_by_group: dict[str, list[dict[str, Any]]] = {}
    curve_rows: list[dict[str, Any]] = []
    curve_times = np.arange(0.0, 1201.0, 2.0)
    all_results: dict[str, list[SimulationResult]] = {}

    for group_name, group in sweeps_config.items():
        if not isinstance(group, Mapping) or "conditions" not in group:
            continue
        rows: list[dict[str, Any]] = []
        group_results: list[SimulationResult] = []
        param_name = str(group.get("parameter_name", group_name))
        param_unit = str(group.get("parameter_unit", ""))
        rule = str(group.get("scan_start_rule", "absolute"))
        for cond in group["conditions"]:
            prog_path = project / cond["programme"]
            prog_cfg = load_json(prog_path)
            prog = Programme.from_config(prog_cfg, source_path=str(prog_path.relative_to(project)))
            if rule == "hold_start_plus":
                scan_start = prog.hold_start_s + float(group.get("scan_start_offset_s", 0.0))
            elif rule == "absolute":
                scan_start = float(group.get("scan_start_s", 0.0))
            else:
                raise ValueError(f"Unknown scan_start_rule: {rule}")
            res = simulate(
                model_config, prog_cfg, scan_config, scan_start_s=scan_start,
                time_step_s=0.5, label=f"{group_name}:{cond['label']}", _surface_cache=cache,
            )
            # Keep programme source info in summary.
            res.summary["programme"]["source_path"] = str(prog_path.relative_to(project))
            res.source_paths["programme"] = str(prog_path.relative_to(project))
            group_results.append(res)
            d = res.summary["drift"]
            sc = res.summary["scan"] or {}
            th = res.summary["thermal"]
            row = {
                "sweep_group": group_name,
                "condition_label": str(cond["label"]),
                "parameter_name": param_name,
                "parameter_value": float(cond["value"]),
                "parameter_unit": param_unit,
                "programme_name": prog.name,
                "programme_file": str(prog_path.relative_to(project)),
                "heating_rate_C_per_min": _programme_rate_C_per_min(prog),
                "hold_duration_s": prog.hold_duration_s,
                "hold_temperature_C": float(prog.temperature_at(0.5 * (prog.hold_start_s + prog.hold_end_s))),
                "scan_start_s": res.geometry.t_start_s if res.geometry else None,
                "scan_end_s": res.geometry.t_end_s if res.geometry else None,
                "dx_peak_abs_um": d["dx_peak_abs_um"],
                "dy_peak_abs_um": d["dy_peak_abs_um"],
                "dz_peak_abs_nm": d["dz_peak_abs_nm"],
                "dx_final_um": d["dx_final_um"],
                "dy_final_um": d["dy_final_um"],
                "dz_final_nm": d["dz_final_nm"],
                "dx_hold_start_um": d["dx_hold_start_um"],
                "dx_hold_end_um": d["dx_hold_end_um"],
                "dx_change_during_hold_um": d["dx_change_during_hold_um"],
                "dy_change_during_hold_um": d["dy_change_during_hold_um"],
                "dz_hold_start_nm": d["dz_hold_start_nm"],
                "dz_hold_end_nm": d["dz_hold_end_nm"],
                "dz_change_during_hold_nm": d["dz_change_during_hold_nm"],
                "dx_rate_hold_start_um_per_s": d["dx_rate_hold_start_um_per_s"],
                "dy_rate_hold_start_um_per_s": d["dy_rate_hold_start_um_per_s"],
                "dz_rate_hold_start_nm_per_s": d["dz_rate_hold_start_nm_per_s"],
                "dz_rate_hold_start_plus_10s_nm_per_s": d["dz_rate_hold_start_plus_10s_nm_per_s"],
                "dz_rate_hold_end_nm_per_s": d["dz_rate_hold_end_nm_per_s"],
                "peak_lateral_speed_um_per_s": d["peak_lateral_speed_um_per_s"],
                "holder_thermal_completion_at_hold_end": th["holder_thermal_completion_at_hold_end"],
                "applied_mean_dx_um": sc.get("applied_mean_dx_um"),
                "applied_mean_dy_um": sc.get("applied_mean_dy_um"),
                "applied_mean_dz_nm": sc.get("applied_mean_dz_nm"),
                "applied_peak_abs_dx_um": sc.get("applied_peak_abs_dx_um"),
                "applied_peak_abs_dy_um": sc.get("applied_peak_abs_dy_um"),
                "applied_peak_abs_dz_nm": sc.get("applied_peak_abs_dz_nm"),
                "image_rmse_nm": sc.get("image_rmse_nm"),
                "image_nrmse_std": sc.get("image_nrmse_std"),
                "image_mean_bias_nm": sc.get("image_mean_bias_nm"),
                "recovered_dx_px": sc.get("recovered_dx_px"),
                "recovered_dy_px": sc.get("recovered_dy_px"),
                "recovered_dx_um": sc.get("recovered_dx_um"),
                "recovered_dy_um": sc.get("recovered_dy_um"),
                "phase_correlation_peak": sc.get("phase_correlation_peak"),
                "phase_shift_dx_error_px": sc.get("phase_shift_dx_error_px"),
                "phase_shift_dy_error_px": sc.get("phase_shift_dy_error_px"),
            }
            rows.append(row)
            # Drift curves for plotting on a common coarse grid; thermal propagation is exact.
            t_c = curve_times[(curve_times >= prog.t_start_s) & (curve_times <= prog.t_end_s)]
            th_c = res.network.propagate(t_c, prog)
            d_c = res.drift_model.displacement_components(th_c)
            for i, t in enumerate(t_c):
                curve_rows.append(
                    {
                        "sweep_group": group_name,
                        "condition_label": str(cond["label"]),
                        "parameter_name": param_name,
                        "parameter_value": float(cond["value"]),
                        "time_s": float(t),
                        "dx_um": float(d_c["dx_um"][i]),
                        "dy_um": float(d_c["dy_um"][i]),
                        "dz_nm": float(d_c["dz_nm"][i]),
                    }
                )
        metrics_by_group[group_name] = rows
        all_results[group_name] = group_results
    return {"metrics": metrics_by_group, "curves": curve_rows, "results": all_results}


def metric_rows_for_scan(res: SimulationResult, group: str, label: str) -> dict[str, Any]:
    """Compact single-run metric row (used for tables in reports)."""
    d = res.summary["drift"]
    sc = res.summary["scan"] or {}
    th = res.summary["thermal"]
    row = {
        "scenario": group,
        "condition_label": label,
        "programme_name": res.programme.name,
        "scan_start_s": res.geometry.t_start_s if res.geometry else None,
        "scan_end_s": res.geometry.t_end_s if res.geometry else None,
        "dx_peak_abs_um": d["dx_peak_abs_um"],
        "dy_peak_abs_um": d["dy_peak_abs_um"],
        "dz_peak_abs_nm": d["dz_peak_abs_nm"],
        "dx_final_um": d["dx_final_um"],
        "dy_final_um": d["dy_final_um"],
        "dz_final_nm": d["dz_final_nm"],
        "dx_hold_start_um": d["dx_hold_start_um"],
        "dx_hold_end_um": d["dx_hold_end_um"],
        "dx_change_during_hold_um": d["dx_change_during_hold_um"],
        "dy_hold_start_um": d["dy_hold_start_um"],
        "dy_hold_end_um": d["dy_hold_end_um"],
        "dy_change_during_hold_um": d["dy_change_during_hold_um"],
        "dz_hold_start_nm": d["dz_hold_start_nm"],
        "dz_hold_end_nm": d["dz_hold_end_nm"],
        "dz_change_during_hold_nm": d["dz_change_during_hold_nm"],
        "dz_rate_hold_start_nm_per_s": d["dz_rate_hold_start_nm_per_s"],
        "dz_rate_hold_start_plus_10s_nm_per_s": d["dz_rate_hold_start_plus_10s_nm_per_s"],
        "dz_rate_hold_end_nm_per_s": d["dz_rate_hold_end_nm_per_s"],
        "peak_lateral_speed_um_per_s": d["peak_lateral_speed_um_per_s"],
        "holder_thermal_completion_at_hold_end": th["holder_thermal_completion_at_hold_end"],
        "image_rmse_nm": sc.get("image_rmse_nm"),
        "image_nrmse_std": sc.get("image_nrmse_std"),
        "image_mean_bias_nm": sc.get("image_mean_bias_nm"),
        "recovered_dx_px": sc.get("recovered_dx_px"),
        "recovered_dy_px": sc.get("recovered_dy_px"),
        "applied_mean_dx_um": sc.get("applied_mean_dx_um"),
        "applied_mean_dy_um": sc.get("applied_mean_dy_um"),
        "applied_mean_dz_nm": sc.get("applied_mean_dz_nm"),
    }
    return row
