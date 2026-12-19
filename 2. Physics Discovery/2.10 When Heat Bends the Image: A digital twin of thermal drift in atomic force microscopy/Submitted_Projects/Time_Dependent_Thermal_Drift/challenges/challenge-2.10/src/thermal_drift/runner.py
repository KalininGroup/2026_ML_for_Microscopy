"""Orchestration: result tables, figure source data, figure export and provenance.

``run_all()`` is the reproducible entry point used by ``run.py --all``.
Scientific computation is delegated to ``pipeline.py``; figure rendering to
``plotting.py``.
"""

from __future__ import annotations

import csv
import datetime as _dt
import importlib
import json
import platform
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .io_utils import load_json, sha256_file, write_csv, write_json
from .pipeline import STATUS, SWEEP_METRIC_COLUMNS, SimulationResult, metric_rows_for_scan, run_sweeps, simulate
from .raster import RasterGeometry, ScanData, inject_uniform_shift
from .surface import SurfaceReference
from .thermal import Programme
from .validation import (
    validate_against_solve_ivp,
    validate_limit_cases,
    validate_synthetic_injection,
    validate_time_step_invariance,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGURE_IDS: tuple[str, ...] = (
    "fig01_methodology_diagram",
    "fig02_temperature_programme_internal_states",
    "fig03_virtual_sensor_readings",
    "fig04_xyz_displacement",
    "fig05_reference_vs_distorted_maps",
    "fig06_parameter_sweeps",
    "fig07_heldout_programme_evaluation",
    "fig08_plateau_continued_drift",
    "fig09_model_validation_and_limitations",
)

TIMESERIES_COLUMNS: tuple[str, ...] = (
    "time_s",
    "T_programme_C",
    "T_stage_C",
    "T_holder_C",
    "T_scanner_C",
    "T_ambient_C",
    "theta_stage_K",
    "theta_holder_K",
    "theta_scanner_K",
    "theta_ambient_K",
    "dx_um",
    "dy_um",
    "dz_nm",
    "dx_dot_um_per_s",
    "dy_dot_um_per_s",
    "dz_dot_nm_per_s",
)

SENSOR_COLUMNS: tuple[str, ...] = (
    "sensor_id",
    "label",
    "placement",
    "time_s",
    "temperature_model_C",
    "noise_C",
    "temperature_observed_C",
    "noise_sigma_C",
    "noise_ar1_rho",
    "seed",
)

SCENARIO_METRIC_COLUMNS: tuple[str, ...] = (
    "scenario",
    "condition_label",
    "programme_name",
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
    "dy_hold_start_um",
    "dy_hold_end_um",
    "dy_change_during_hold_um",
    "dz_hold_start_nm",
    "dz_hold_end_nm",
    "dz_change_during_hold_nm",
    "dz_rate_hold_start_nm_per_s",
    "dz_rate_hold_start_plus_10s_nm_per_s",
    "dz_rate_hold_start_plus_20s_nm_per_s",
    "dz_rate_hold_end_nm_per_s",
    "peak_lateral_speed_um_per_s",
    "holder_thermal_completion_at_hold_end",
    "image_rmse_nm",
    "image_nrmse_std",
    "image_mean_bias_nm",
    "recovered_dx_px",
    "recovered_dy_px",
    "applied_mean_dx_um",
    "applied_mean_dy_um",
    "applied_mean_dz_nm",
)


def _timeseries_comment(res: SimulationResult, extra: str = "") -> str:
    return (
        f"{STATUS} | programme={res.programme.name} | source={res.source_paths.get('programme')} | "
        f"units: time s, temperatures degC, excess K, x/y drift um, z drift nm, rates per s | {extra}"
    )


def _write_timeseries(path: Path, res: SimulationResult, extra: str = "") -> None:
    write_csv(path, TIMESERIES_COLUMNS, res.timeseries_rows(), header_comment=_timeseries_comment(res, extra))


def _write_sensors(path: Path, res: SimulationResult) -> None:
    write_csv(
        path,
        SENSOR_COLUMNS,
        res.sensor_long_rows(),
        header_comment=(
            f"{STATUS} | programme={res.programme.name} | virtual holder sensors; additive stationary AR(1) readout noise | "
            "temperatures degC; noise_C is zero-mean additive noise"
        ),
    )


def _rel_source(path: str | None, root: Path) -> str | None:
    """Return a project-relative POSIX-style source path when possible."""
    if path is None:
        return None
    p = Path(path)
    try:
        return str(p.resolve().relative_to(root.resolve())).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


def _summary_with_source(res: SimulationResult, role: str) -> dict[str, Any]:
    payload = json.loads(json.dumps(res.summary))
    payload["run_role"] = role
    payload["source_paths"] = dict(res.source_paths)
    payload["programme_file"] = res.source_paths.get("programme")
    payload["model_config_file"] = res.source_paths.get("model_config")
    payload["scan_config_file"] = res.source_paths.get("scan_config")
    payload["project_title"] = "Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy"
    payload["official_challenge"] = "2.10 When Heat Bends the Image: A Digital Twin of Thermal Drift in Atomic Force Microscopy"
    payload["team"] = "MTC"
    return payload


def _write_maps_csv(path: Path, scan: ScanData, comment: str) -> None:
    """Write a plot-ready long-form map table (one row per pixel)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ny, nx = scan.ref_nm.shape
    with path.open("w", encoding="utf-8", newline="") as fh:
        fh.write(f"# {comment}\n")
        writer = csv.writer(fh)
        writer.writerow(["x_um", "y_um", "reference_nm", "distorted_nm", "difference_nm", "dx_um", "dy_um", "dz_nm"])
        for i in range(ny):
            y = float(scan.y_um[i])
            for j in range(nx):
                writer.writerow(
                    [
                        f"{float(scan.x_um[j]):.6f}",
                        f"{y:.6f}",
                        f"{float(scan.ref_nm[i, j]):.6f}",
                        f"{float(scan.distorted_nm[i, j]):.6f}",
                        f"{float(scan.difference_nm[i, j]):.6f}",
                        f"{float(scan.dx_um[i, j]):.8f}",
                        f"{float(scan.dy_um[i, j]):.8f}",
                        f"{float(scan.dz_nm[i, j]):.6f}",
                    ]
                )


def _scan_meta(res: SimulationResult, scan_cfg: Mapping[str, Any], extra: dict[str, Any] | None = None) -> dict[str, Any]:
    if res.scan is None:
        raise ValueError("Simulation result has no scan.")
    meta = res.scan.metadata()
    meta.update(
        {
            "run_label": res.label,
            "programme_name": res.programme.name,
            "programme_file": res.source_paths.get("programme"),
            "scan_config_file": res.source_paths.get("scan_config"),
            "status": STATUS,
            "surface_description": scan_cfg.get("surface", {}).get("description", ""),
            "zoom_region_um": scan_cfg.get("surface", {}).get("zoom_region_um"),
            "reference_surface_seed": scan_cfg.get("surface", {}).get("seed"),
            "interpolation": "cubic RectBivariateSpline on extended reference grid",
            "sign_convention": "d = u_surface - u_tip; z_dist(x,y) = z_ref(x-dx, y-dy) + dz; positive dx/dy shifts features toward +x/+y; positive dz raises height",
        }
    )
    if extra:
        meta.update(extra)
    return meta


def _figure_source_comment(fig_id: str, description: str, sources: str) -> str:
    return f"{fig_id} | synthetic digital twin figure source data | {description} | sources: {sources} | {STATUS}"


def _write_figure_data(
    fig_dir_data: Path,
    nominal: SimulationResult,
    heldout: SimulationResult,
    sweep_metrics_rows: list[dict[str, Any]],
    sweep_curves: list[dict[str, Any]],
    model_cfg: Mapping[str, Any],
    nominal_scan_cfg: Mapping[str, Any],
    heldout_scan_cfg: Mapping[str, Any],
    validation: dict[str, Any],
    injection_zoom_rows: list[dict[str, Any]],
    error_series_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Write plot-ready CSV/JSON source data for every figure (fig01..fig09)."""
    fig_dir_data.mkdir(parents=True, exist_ok=True)

    # --- fig01: methodology schematic source (parameters and workflow text) ---
    nf = model_cfg["nodes"]
    nodes = [
        {
            "id": n["id"],
            "label": n.get("label", n["id"]),
            "capacitance_J_per_K": n["capacitance_J_per_K"],
            "represented_effect": n.get("represented_effect", ""),
        }
        for n in nf
    ]
    fig01 = {
        "figure_id": "fig01_methodology_diagram",
        "title": "Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy",
        "subtitle": "Methodology diagram (schematic, not data) — illustrative synthetic digital twin; no experimental calibration",
        "status": STATUS,
        "flow": [
            {
                "id": "input",
                "step": "1",
                "title": "Thermal input",
                "lines": [
                    "Prescribed stage programme",
                    "T_prog(t): heat → hold → cool",
                    "Separate JSON from model",
                    "Nominal, held-out & sweeps",
                ],
            },
            {
                "id": "thermal",
                "step": "2",
                "title": "Four-node RC network",
                "lines": [
                    "C dθ/dt = −L θ + g u(t)",
                    "θ = T − T_ambient (K)",
                    "Nodes: stage, holder,",
                    "scanner, ambient enclosure",
                    "Exact piecewise-linear expm",
                ],
            },
            {
                "id": "observables",
                "step": "3",
                "title": "Observables",
                "lines": [
                    "Internal θ(t) → 4 virtual",
                    "holder sensors + AR(1) noise",
                    "d(t) = B θ(t): dx, dy (µm),",
                    "dz (nm) via lever-arm terms",
                    "B in µm/K (illustrative)",
                ],
            },
            {
                "id": "raster",
                "step": "4",
                "title": "Timed raster scan",
                "lines": [
                    "256×256, fast x / slow y",
                    "t_ij = centre of pixel dwell",
                    "Return flyback between lines",
                    "Reference height map",
                    "z_ref(x, y) synthetic",
                ],
            },
            {
                "id": "output",
                "step": "5",
                "title": "Distorted AFM map",
                "lines": [
                    "z_dist(x,y) =",
                    "z_ref(x − dx(t), y − dy(t))",
                    "+ dz(t)",
                    "Image error, phase shift",
                    "Plateau-drift metrics",
                ],
            },
        ],
        "nodes": nodes,
        "sensors": [
            {"id": c["id"], "label": c.get("label", c["id"]), "noise_sigma_C": c["noise_sigma_C"], "noise_ar1_rho": c["noise_ar1_rho"]}
            for c in model_cfg["sensors"]["channels"]
        ],
        "key_parameters": {
            "ambient_temperature_C": model_cfg["ambient_temperature_C"],
            "thermomechanical_coefficients_um_per_K": model_cfg["thermomechanical_coefficients_um_per_K"],
            "time_constants_s": nominal.summary["thermal"]["time_constants_s"],
            "nominal_scan": nominal.scan.metadata() if nominal.scan else None,
        },
        "footer": "Scope: reduced thermal + linear thermomechanical + timed raster distortion model. Not a full AFM controller/instrument twin; parameters are assumed, not calibrated. Deep learning is not used.",
        "sources": "configs/model.json; configs/scan.json; configs/programmes/nominal.json",
    }
    write_json(fig_dir_data / "fig01_methodology_source.json", fig01)

    # --- fig02: nominal thermal response ---
    cols02 = ["time_s", "T_programme_C", "T_stage_C", "T_holder_C", "T_scanner_C", "T_ambient_C"]
    rows02 = [
        {k: float(res_val) for k, res_val in zip(cols02, (nominal.time_s[i], nominal.T_programme_C[i], nominal.T_nodes_C["stage"][i], nominal.T_nodes_C["holder"][i], nominal.T_nodes_C["scanner"][i], nominal.T_nodes_C["ambient"][i]))}
        for i in range(nominal.time_s.size)
    ]
    write_csv(
        fig_dir_data / "fig02_thermal_timeseries.csv",
        cols02,
        rows02,
        header_comment=_figure_source_comment("fig02", "Nominal internal node temperatures and prescribed programme (degC vs s)", "results/nominal_timeseries.csv; configs/model.json; configs/programmes/nominal.json"),
    )

    # --- fig03: virtual sensors ---
    write_csv(
        fig_dir_data / "fig03_virtual_sensors.csv",
        SENSOR_COLUMNS,
        nominal.sensor_long_rows(),
        header_comment=_figure_source_comment("fig03", "Virtual holder sensor readings: noise-free model and noisy observed values (degC vs s)", "results/nominal_sensors.csv; configs/model.json sensors"),
    )

    # --- fig04: xyz displacement ---
    cols04 = ["time_s", "dx_um", "dy_um", "dz_nm", "dx_dot_um_per_s", "dy_dot_um_per_s", "dz_dot_nm_per_s"]
    rows04 = [
        {k: float(res_val) for k, res_val in zip(cols04, (nominal.time_s[i], nominal.drift["dx_um"][i], nominal.drift["dy_um"][i], nominal.drift["dz_nm"][i], nominal.rates["dx_dot_um_per_s"][i], nominal.rates["dy_dot_um_per_s"][i], nominal.rates["dz_dot_nm_per_s"][i]))}
        for i in range(nominal.time_s.size)
    ]
    write_csv(
        fig_dir_data / "fig04_xyz_displacement.csv",
        cols04,
        rows04,
        header_comment=_figure_source_comment("fig04", "Nominal relative tip-sample displacement and rates (dx,dy um; dz nm)", "results/nominal_timeseries.csv"),
    )
    write_json(
        fig_dir_data / "fig04_xyz_meta.json",
        {
            "hold_start_s": nominal.programme.hold_start_s,
            "hold_end_s": nominal.programme.hold_end_s,
            "scan_start_s": nominal.geometry.t_start_s if nominal.geometry else None,
            "scan_end_s": nominal.geometry.t_end_s if nominal.geometry else None,
            "drift": nominal.summary["drift"],
            "status": STATUS,
            "sources": ["results/nominal_timeseries.csv", "results/nominal_summary.json"],
        },
    )

    # --- fig05: nominal reference vs distorted maps ---
    if nominal.scan is None:
        raise ValueError("Nominal simulation has no scan.")
    _write_maps_csv(
        fig_dir_data / "fig05_nominal_maps.csv",
        nominal.scan,
        _figure_source_comment("fig05", "Nominal 256x256 reference, distorted, difference and drift maps (x,y um; heights nm)", "configs/scan.json; configs/programmes/nominal.json; results/nominal_summary.json"),
    )
    write_json(fig_dir_data / "fig05_nominal_scan_meta.json", _scan_meta(nominal, nominal_scan_cfg, {"sources": ["results/nominal_summary.json", "results/nominal_timeseries.csv"]}))

    # --- fig06: sweeps ---
    write_csv(
        fig_dir_data / "fig06_sweep_curves.csv",
        ["sweep_group", "condition_label", "parameter_name", "parameter_value", "time_s", "dx_um", "dy_um", "dz_nm"],
        sweep_curves,
        header_comment=_figure_source_comment("fig06", "Drift curves for heating-rate and hold-duration sweep conditions", "configs/sweeps.json; configs/programmes/sweep_*.json; results/sweep_*_metrics.csv"),
    )
    write_csv(
        fig_dir_data / "fig06_sweep_metrics.csv",
        SWEEP_METRIC_COLUMNS,
        sweep_metrics_rows,
        header_comment=_figure_source_comment("fig06", "Drift and image metrics for every heating-rate and hold-duration sweep condition", "results/sweep_heating_rate_metrics.csv; results/sweep_hold_duration_metrics.csv"),
    )
    write_json(
        fig_dir_data / "fig06_sweep_meta.json",
        {
            "description": "heating-rate and hold-duration sweeps; scan starts at hold_start+5 s for heating-rate sweep and at t=330 s for hold-duration sweep",
            "status": STATUS,
            "sources": ["configs/sweeps.json", "results/sweep_heating_rate_metrics.csv", "results/sweep_hold_duration_metrics.csv"],
        },
    )

    # --- fig07: held-out programme ---
    cols07 = ["time_s", "T_programme_C", "T_stage_C", "T_holder_C", "T_scanner_C", "T_ambient_C", "dx_um", "dy_um", "dz_nm"]
    rows07 = [
        {k: float(res_val) for k, res_val in zip(cols07, (heldout.time_s[i], heldout.T_programme_C[i], heldout.T_nodes_C["stage"][i], heldout.T_nodes_C["holder"][i], heldout.T_nodes_C["scanner"][i], heldout.T_nodes_C["ambient"][i], heldout.drift["dx_um"][i], heldout.drift["dy_um"][i], heldout.drift["dz_nm"][i]))}
        for i in range(heldout.time_s.size)
    ]
    write_csv(
        fig_dir_data / "fig07_heldout_timeseries.csv",
        cols07,
        rows07,
        header_comment=_figure_source_comment("fig07", "Held-out programme internal temperatures and x/y/z drift", "results/heldout_timeseries.csv; configs/programmes/heldout.json"),
    )
    if heldout.scan is None:
        raise ValueError("Held-out simulation has no scan.")
    _write_maps_csv(
        fig_dir_data / "fig07_heldout_maps.csv",
        heldout.scan,
        _figure_source_comment("fig07", "Held-out 256x256 reference, distorted, difference and drift maps", "configs/scan_heldout.json; configs/programmes/heldout.json; results/heldout_summary.json"),
    )
    write_json(
        fig_dir_data / "fig07_heldout_scan_meta.json",
        _scan_meta(heldout, heldout_scan_cfg, {"sources": ["results/heldout_summary.json", "results/heldout_timeseries.csv"]}),
    )

    # --- fig08: plateau continued drift (nominal hold zoom) ---
    hs, he = nominal.programme.hold_start_s, nominal.programme.hold_end_s
    mask = (nominal.time_s >= hs - 1e-9) & (nominal.time_s <= he + 1e-9)
    hold_rows = []
    for i in np.where(mask)[0]:
        hold_rows.append(
            {
                "time_s": float(nominal.time_s[i]),
                "T_programme_C": float(nominal.T_programme_C[i]),
                "T_stage_C": float(nominal.T_nodes_C["stage"][i]),
                "T_holder_C": float(nominal.T_nodes_C["holder"][i]),
                "T_scanner_C": float(nominal.T_nodes_C["scanner"][i]),
                "T_ambient_C": float(nominal.T_nodes_C["ambient"][i]),
                "dx_um": float(nominal.drift["dx_um"][i]),
                "dy_um": float(nominal.drift["dy_um"][i]),
                "dz_nm": float(nominal.drift["dz_nm"][i]),
                "dx_dot_nm_per_s": float(1000.0 * nominal.rates["dx_dot_um_per_s"][i]),
                "dy_dot_nm_per_s": float(1000.0 * nominal.rates["dy_dot_um_per_s"][i]),
                "dz_dot_nm_per_s": float(nominal.rates["dz_dot_nm_per_s"][i]),
            }
        )
    write_csv(
        fig_dir_data / "fig08_plateau_hold_timeseries.csv",
        list(hold_rows[0].keys()),
        hold_rows,
        header_comment=_figure_source_comment("fig08", "Nominal hold-phase zoom: temperatures (degC), displacement (um, nm) and rates (nm/s)", "results/nominal_timeseries.csv; results/nominal_summary.json"),
    )
    write_json(
        fig_dir_data / "fig08_plateau_meta.json",
        {
            "hold_start_s": hs,
            "hold_end_s": he,
            "hold_duration_s": he - hs,
            "hold_temperature_C": nominal.programme.temperature_at(0.5 * (hs + he)),
            "thermal": nominal.summary["thermal"],
            "drift": nominal.summary["drift"],
            "status": STATUS,
            "sources": ["results/nominal_summary.json", "results/nominal_timeseries.csv"],
        },
    )

    # --- fig09: validation & limitations ---
    fig09 = {
        "figure_id": "fig09_model_validation_and_limitations",
        "status": STATUS,
        "validation": validation,
        "injection": validation.get("synthetic_injection", {}),
        "zoom_region_um": nominal_scan_cfg.get("surface", {}).get("zoom_region_um"),
        "limitations": [
            "Four-node linear RC network; no spatial gradients or FEM geometry.",
            "Illustrative effective coefficients (µm/K); not calibrated.",
            "No experimental data, fitting, or instrument calibration.",
            "Sensor noise: additive AR(1) readout only; no feedback.",
            "Synthetic reference surface; not an external AFM dataset.",
            "Trace-only raster; no PI loop, resonance, or tip–sample physics.",
            "Reduced thermal-drift twin, not a full AFM instrument; no deep learning.",
        ],
        "sources": "results/validation_summary.json; results/figure_data/fig09_validation_error_series.csv; results/figure_data/fig09_injection_zoom_map.csv",
    }
    write_json(fig_dir_data / "fig09_validation_source.json", fig09)
    write_csv(
        fig_dir_data / "fig09_validation_error_series.csv",
        ["time_s", "abs_error_stage_C", "abs_error_holder_C", "abs_error_scanner_C", "abs_error_ambient_C"],
        error_series_rows,
        header_comment=_figure_source_comment("fig09", "Absolute temperature difference between exact piecewise-linear expm propagation and independent DOP853 solve_ivp reference", "results/validation_summary.json; thermal_drift.validation.validate_against_solve_ivp"),
    )
    write_csv(
        fig_dir_data / "fig09_injection_zoom_map.csv",
        ["x_um", "y_um", "reference_nm", "injected_nm", "difference_nm"],
        injection_zoom_rows,
        header_comment=_figure_source_comment("fig09", "Known uniform shift (+3.5 px x, -2.0 px y) and +18 nm vertical offset injected into the synthetic reference; zoom subset", "thermal_drift.validation.validate_synthetic_injection; configs/scan.json"),
    )
    return {
        "fig01_methodology_diagram": ["results/figure_data/fig01_methodology_source.json"],
        "fig02_temperature_programme_internal_states": ["results/figure_data/fig02_thermal_timeseries.csv"],
        "fig03_virtual_sensor_readings": ["results/figure_data/fig03_virtual_sensors.csv"],
        "fig04_xyz_displacement": ["results/figure_data/fig04_xyz_displacement.csv", "results/figure_data/fig04_xyz_meta.json"],
        "fig05_reference_vs_distorted_maps": ["results/figure_data/fig05_nominal_maps.csv", "results/figure_data/fig05_nominal_scan_meta.json"],
        "fig06_parameter_sweeps": ["results/figure_data/fig06_sweep_curves.csv", "results/figure_data/fig06_sweep_metrics.csv", "results/figure_data/fig06_sweep_meta.json"],
        "fig07_heldout_programme_evaluation": ["results/figure_data/fig07_heldout_timeseries.csv", "results/figure_data/fig07_heldout_maps.csv", "results/figure_data/fig07_heldout_scan_meta.json"],
        "fig08_plateau_continued_drift": ["results/figure_data/fig08_plateau_hold_timeseries.csv", "results/figure_data/fig08_plateau_meta.json"],
        "fig09_model_validation_and_limitations": ["results/figure_data/fig09_validation_source.json", "results/figure_data/fig09_validation_error_series.csv", "results/figure_data/fig09_injection_zoom_map.csv"],
    }


def _package_versions() -> dict[str, str]:
    out = {"python": sys.version.split()[0], "platform": platform.platform()}
    for mod in ("numpy", "scipy", "matplotlib", "pandas", "PIL", "pytest", "pypdf"):
        try:
            m = importlib.import_module(mod)
            out[mod] = str(getattr(m, "__version__", "unknown"))
        except Exception:
            out[mod] = "not importable"
    return out


def _write_provenance(out_dir: Path, model_path: Path, config_paths: Sequence[Path], project_root: Path,
                      figure_sources: Mapping[str, Sequence[str]], command: str) -> None:
    config_hashes = {str(p.relative_to(project_root)).replace("\\", "/"): sha256_file(p) for p in config_paths if p.exists()}
    payload = {
        "status": STATUS,
        "project_title": "Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy",
        "official_challenge": "2.10 When Heat Bends the Image: A Digital Twin of Thermal Drift in Atomic Force Microscopy (Denis Alikin, University of Aveiro)",
        "team": "MTC",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "command": command,
        "python_and_packages": _package_versions(),
        "config_sha256": config_hashes,
        "figure_source_data_map": {k: list(v) for k, v in figure_sources.items()},
        "notes": [
            "All numerical values come from executed code on synthetic inputs.",
            "No experimental data were used; parameters are illustrative assumptions, not calibrated measurements.",
            "No paid API/model or deep learning was used.",
        ],
    }
    write_json(out_dir / "provenance.json", payload)


def run_all(
    project_dir: str | Path | None = None,
    out_dir: str | Path | None = None,
    fig_dir: str | Path | None = None,
    make_figures: bool = True,
    command: str = "python run.py --all",
) -> dict[str, Any]:
    """Run nominal, held-out, sweeps, validation; write tables, figures, provenance."""
    root = Path(project_dir) if project_dir is not None else PROJECT_ROOT
    out = Path(out_dir) if out_dir is not None else root / "results"
    figs = Path(fig_dir) if fig_dir is not None else root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    fig_data = out / "figure_data"
    fig_data.mkdir(parents=True, exist_ok=True)

    model_path = root / "configs" / "model.json"
    nominal_path = root / "configs" / "programmes" / "nominal.json"
    heldout_path = root / "configs" / "programmes" / "heldout.json"
    scan_nominal_path = root / "configs" / "scan.json"
    scan_heldout_path = root / "configs" / "scan_heldout.json"
    scan_sweep_path = root / "configs" / "scan_sweep.json"
    sweeps_path = root / "configs" / "sweeps.json"

    model_cfg = load_json(model_path)
    nominal_cfg = load_json(nominal_path)
    heldout_cfg = load_json(heldout_path)
    scan_nominal_cfg = load_json(scan_nominal_path)
    scan_heldout_cfg = load_json(scan_heldout_path)
    scan_sweep_cfg = load_json(scan_sweep_path)
    sweeps_cfg = load_json(sweeps_path)

    surface_cache: dict[str, SurfaceReference] = {}

    # 1. Nominal and held-out runs (separate programme files).
    nominal = simulate(model_cfg, nominal_path, scan_nominal_path, label="nominal", _surface_cache=surface_cache)
    heldout = simulate(model_cfg, heldout_path, scan_heldout_path, label="heldout", _surface_cache=surface_cache)
    for _res in (nominal, heldout):
        _res.source_paths = {k: _rel_source(v, root) for k, v in _res.source_paths.items()}
        _res.summary["programme"]["source_path"] = _rel_source(_res.summary["programme"].get("source_path"), root)
    _write_timeseries(out / "nominal_timeseries.csv", nominal)
    _write_sensors(out / "nominal_sensors.csv", nominal)
    write_json(out / "nominal_summary.json", _summary_with_source(nominal, "nominal heat-hold-cool run"))
    _write_timeseries(out / "heldout_timeseries.csv", heldout)
    _write_sensors(out / "heldout_sensors.csv", heldout)
    write_json(out / "heldout_summary.json", _summary_with_source(heldout, "independent held-out programme run"))
    if nominal.scan is not None:
        write_json(out / "nominal_scan_metadata.json", _scan_meta(nominal, scan_nominal_cfg))
    if heldout.scan is not None:
        write_json(out / "heldout_scan_metadata.json", _scan_meta(heldout, scan_heldout_cfg))

    # 2. Sweeps.
    sweep_out = run_sweeps(model_cfg, sweeps_cfg, root, scan_sweep_path, surface_cache=surface_cache)
    sweep_metrics_by_group = sweep_out["metrics"]
    sweep_curves = sweep_out["curves"]
    for group_name, rows in sweep_metrics_by_group.items():
        fname = f"sweep_{group_name}_metrics.csv"
        write_csv(
            out / fname,
            SWEEP_METRIC_COLUMNS,
            rows,
            header_comment=(
                f"{STATUS} | sweep={group_name} | programme files in configs/programmes | image metrics from configs/scan_sweep.json with per-condition scan start | {group_name} sweep"
            ),
        )
    all_sweep_rows: list[dict[str, Any]] = []
    for rows in sweep_metrics_by_group.values():
        all_sweep_rows.extend(rows)

    # 3. Scenario metrics table (nominal, held-out, all sweep conditions).
    scenario_rows: list[dict[str, Any]] = []
    for res, role, label in ((nominal, "nominal", "nominal"), (heldout, "heldout", "heldout")):
        row = metric_rows_for_scan(res, role, label)
        row["dz_rate_hold_start_plus_20s_nm_per_s"] = res.summary["drift"]["dz_rate_hold_start_plus_20s_nm_per_s"]
        scenario_rows.append(row)
    for group_name, rows in sweep_metrics_by_group.items():
        for r in rows:
            scenario_rows.append(
                {
                    "scenario": group_name,
                    "condition_label": r["condition_label"],
                    "programme_name": r["programme_name"],
                    "scan_start_s": r["scan_start_s"],
                    "scan_end_s": r["scan_end_s"],
                    "dx_peak_abs_um": r["dx_peak_abs_um"],
                    "dy_peak_abs_um": r["dy_peak_abs_um"],
                    "dz_peak_abs_nm": r["dz_peak_abs_nm"],
                    "dx_final_um": r["dx_final_um"],
                    "dy_final_um": r["dy_final_um"],
                    "dz_final_nm": r["dz_final_nm"],
                    "dx_hold_start_um": r["dx_hold_start_um"],
                    "dx_hold_end_um": r["dx_hold_end_um"],
                    "dx_change_during_hold_um": r["dx_change_during_hold_um"],
                    "dy_hold_start_um": None,
                    "dy_hold_end_um": None,
                    "dy_change_during_hold_um": r["dy_change_during_hold_um"],
                    "dz_hold_start_nm": r["dz_hold_start_nm"],
                    "dz_hold_end_nm": r["dz_hold_end_nm"],
                    "dz_change_during_hold_nm": r["dz_change_during_hold_nm"],
                    "dz_rate_hold_start_nm_per_s": r["dz_rate_hold_start_nm_per_s"],
                    "dz_rate_hold_start_plus_10s_nm_per_s": r["dz_rate_hold_start_plus_10s_nm_per_s"],
                    "dz_rate_hold_start_plus_20s_nm_per_s": None,
                    "dz_rate_hold_end_nm_per_s": r["dz_rate_hold_end_nm_per_s"],
                    "peak_lateral_speed_um_per_s": r["peak_lateral_speed_um_per_s"],
                    "holder_thermal_completion_at_hold_end": r["holder_thermal_completion_at_hold_end"],
                    "image_rmse_nm": r["image_rmse_nm"],
                    "image_nrmse_std": r["image_nrmse_std"],
                    "image_mean_bias_nm": r["image_mean_bias_nm"],
                    "recovered_dx_px": r["recovered_dx_px"],
                    "recovered_dy_px": r["recovered_dy_px"],
                    "applied_mean_dx_um": r["applied_mean_dx_um"],
                    "applied_mean_dy_um": r["applied_mean_dy_um"],
                    "applied_mean_dz_nm": r["applied_mean_dz_nm"],
                }
            )
    write_csv(
        out / "scenario_metrics.csv",
        SCENARIO_METRIC_COLUMNS,
        scenario_rows,
        header_comment=f"{STATUS} | scalar drift and image metrics for nominal, held-out and sweep runs",
    )

    # 4. Validation checks.
    ode_check = validate_against_solve_ivp(model_cfg, nominal_path, return_series=True)
    series = ode_check.pop("series")
    time_step_check = validate_time_step_invariance(model_cfg, nominal_path)
    injection_check = validate_synthetic_injection(scan_nominal_cfg, shift_x_px=3.5, shift_y_px=-2.0, offset_nm=18.0)
    limit_checks = validate_limit_cases(model_cfg, nominal_path)
    validation = {
        "status": STATUS,
        "solver_consistency": ode_check,
        "time_step_invariance": time_step_check,
        "synthetic_injection": injection_check,
        "limit_cases": limit_checks,
        "all_pass": bool(
            ode_check["pass"] and time_step_check["pass"] and injection_check["pass"]
            and limit_checks["zero_excitation"]["pass"] and limit_checks["long_time_equilibrium"]["pass"]
        ),
    }
    write_json(out / "validation_summary.json", validation)

    # 5. Plot-ready figure source data.
    error_series_rows = []
    for i in range(series["time_s"].size):
        row = {"time_s": float(series["time_s"][i])}
        for nid in ("stage", "holder", "scanner", "ambient"):
            row[f"abs_error_{nid}_C"] = float(series["abs_error_by_node_C"][nid][i])
        error_series_rows.append(row)

    # Zoom map for the synthetic injection check (actual injected scan).
    surface = SurfaceReference.from_scan_config(scan_nominal_cfg)
    geom = RasterGeometry.from_config(scan_nominal_cfg)
    inj_scan = inject_uniform_shift(surface, geom, 3.5, -2.0, 18.0)
    zoom = scan_nominal_cfg["surface"].get("zoom_region_um", [0, geom.fov_x_um, 0, geom.fov_y_um])
    xmin, xmax, ymin, ymax = [float(v) for v in zoom]
    injection_zoom_rows = []
    for iy, y in enumerate(inj_scan.y_um):
        if not (ymin <= y <= ymax):
            continue
        for ix, x in enumerate(inj_scan.x_um):
            if not (xmin <= x <= xmax):
                continue
            injection_zoom_rows.append(
                {
                    "x_um": float(x),
                    "y_um": float(y),
                    "reference_nm": float(inj_scan.ref_nm[iy, ix]),
                    "injected_nm": float(inj_scan.distorted_nm[iy, ix]),
                    "difference_nm": float(inj_scan.difference_nm[iy, ix]),
                }
            )

    figure_sources = _write_figure_data(
        fig_data, nominal, heldout, all_sweep_rows, sweep_curves, model_cfg,
        scan_nominal_cfg, scan_heldout_cfg, validation, injection_zoom_rows, error_series_rows,
    )

    # 6. Figures (all four export formats) and figure validation report.
    figure_report = None
    if make_figures:
        from . import plotting

        plotting.generate_all_figures(fig_data, figs, root)
        figure_report = plotting.finalize_figures(fig_data, figs, root)

    # 7. Provenance.
    config_paths = [model_path, scan_nominal_path, scan_heldout_path, scan_sweep_path, sweeps_path]
    config_paths.extend(sorted((root / "configs" / "programmes").glob("*.json")))
    _write_provenance(out, model_path, config_paths, root, figure_sources, command)

    # 8. Bundle of key actual numbers for reporting (also used by notebook/docs checks).
    key_results = {
        "status": STATUS,
        "nominal": _summary_with_source(nominal, "nominal"),
        "heldout": _summary_with_source(heldout, "heldout"),
        "sweeps": {g: rows for g, rows in sweep_metrics_by_group.items()},
        "validation": validation,
        "figure_export_report": figure_report,
    }
    write_json(out / "run_key_results.json", key_results)
    return {
        "nominal": nominal,
        "heldout": heldout,
        "sweeps": sweep_out,
        "validation": validation,
        "figure_report": figure_report,
        "figure_sources": figure_sources,
    }


def run_single(
    model_config_path: str | Path,
    programme_path: str | Path,
    scan_config_path: str | Path | None,
    out_dir: str | Path,
    fig_dir: str | Path | None = None,
    scan_start_s: float | None = None,
    time_step_s: float | None = None,
    label: str | None = None,
    make_plot: bool = False,
) -> SimulationResult:
    """Run one model/programme pair independently and write basic result tables."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_cfg = load_json(model_config_path)
    res = simulate(
        model_cfg,
        programme_path,
        scan_config_path,
        scan_start_s=scan_start_s,
        time_step_s=time_step_s,
        label=label,
    )
    tag = res.label
    _write_timeseries(out / f"{tag}_timeseries.csv", res)
    _write_sensors(out / f"{tag}_sensors.csv", res)
    write_json(out / f"{tag}_summary.json", _summary_with_source(res, "single independent run"))
    if res.scan is not None and res.scan_config is not None:
        write_json(out / f"{tag}_scan_metadata.json", _scan_meta(res, res.scan_config))
    if make_plot:
        if fig_dir is None:
            fig_dir = out.parent / "figures" / "single_run"
        from . import plotting

        plotting.plot_single_run_overview(res, Path(fig_dir), tag)
    return res
