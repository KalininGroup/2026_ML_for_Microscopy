"""End-to-end pipeline, sweep and CLI tests."""

from __future__ import annotations

import copy
import json
import subprocess
import sys

import numpy as np
import pytest

from thermal_drift.io_utils import load_json
from thermal_drift.pipeline import SWEEP_METRIC_COLUMNS, run_sweeps, simulate


def test_simulate_shapes_units_and_summary_consistency(model_cfg, nominal_cfg, scan_cfg_light):
    res = simulate(model_cfg, nominal_cfg, scan_cfg_light, time_step_s=1.0, label="test_nominal")
    n_t = res.time_s.size
    assert n_t > 1000
    assert np.all(np.diff(res.time_s) > 0)
    assert res.time_s[0] == 0.0 and res.time_s[-1] == 1020.0
    assert res.theta["stage"].shape == (n_t,)
    assert res.T_nodes_C["holder"].shape == (n_t,)
    assert np.all(np.isfinite(res.drift["dx_um"])) and np.all(np.isfinite(res.drift["dz_nm"]))
    assert np.all(np.isfinite(res.rates["dz_dot_nm_per_s"]))
    # Summary numbers are derived consistently from the arrays.
    s = res.summary
    assert s["status"].startswith("SYNTHETIC_DIGITAL_TWIN")
    assert np.isclose(s["drift"]["dx_peak_abs_um"], float(np.max(np.abs(res.drift["dx_um"]))), atol=1e-12)
    assert np.isclose(s["drift"]["dy_peak_abs_um"], float(np.max(np.abs(res.drift["dy_um"]))), atol=1e-12)
    assert np.isclose(s["drift"]["dz_peak_abs_nm"], float(np.max(np.abs(res.drift["dz_nm"]))), atol=1e-12)
    ih0 = int(np.argmin(np.abs(res.time_s - 240.0)))
    ih1 = int(np.argmin(np.abs(res.time_s - 540.0)))
    assert np.isclose(s["drift"]["dz_hold_start_nm"], res.drift["dz_nm"][ih0], atol=1e-12)
    assert np.isclose(s["drift"]["dz_hold_end_nm"], res.drift["dz_nm"][ih1], atol=1e-12)
    assert np.isclose(s["drift"]["dz_change_during_hold_nm"], res.drift["dz_nm"][ih1] - res.drift["dz_nm"][ih0], atol=1e-12)
    # Scan object: 128x128, timestamps, maps and metrics.
    scan = res.scan
    assert scan is not None and res.geometry is not None
    assert scan.ref_nm.shape == (128, 128) and scan.distorted_nm.shape == (128, 128)
    assert scan.t_pixel_s.shape == (128, 128)
    assert np.allclose(scan.t_pixel_s, 110.0 + np.arange(128)[:, None] * res.geometry.line_time_s + (np.arange(128)[None, :] + 0.5) * 0.002)
    assert np.allclose(scan.difference_nm, scan.distorted_nm - scan.ref_nm, atol=1e-10)
    assert s["scan"]["image_rmse_nm"] > 10.0  # visible drift-induced distortion
    assert s["scan"]["image_rmse_nm"] == pytest.approx(scan.metrics["image_rmse_nm"], rel=1e-12)
    assert s["scan"]["t_start_s"] == 110.0
    # Sensor table is long form with exactly 4 channels and regular 1 s clock.
    times = res.sensors["time_s"]
    assert len(res.sensors["channels"]) == 4
    assert np.allclose(np.diff(times), 1.0) and times[0] == 0.0 and times[-1] == 1020.0
    rows = res.sensor_long_rows()
    assert len(rows) == 4 * times.size
    # Timeseries rows are finite and correctly named.
    ts_rows = res.timeseries_rows()
    assert all(np.isfinite(ts_rows[0][k]) for k in ("dx_um", "dz_nm", "T_holder_C"))


def test_sweeps_run_end_to_end_with_expected_effects(model_cfg, sweeps_cfg, project_root, scan_cfg_light):
    out = run_sweeps(model_cfg, sweeps_cfg, project_root, scan_cfg_light, surface_cache={})
    assert set(out["metrics"].keys()) == {"heating_rate", "hold_duration"}
    assert len(out["metrics"]["heating_rate"]) == 3
    assert len(out["metrics"]["hold_duration"]) == 4
    for group, rows in out["metrics"].items():
        for row in rows:
            assert set(row.keys()) == set(SWEEP_METRIC_COLUMNS)
            for k, v in row.items():
                if k not in ("sweep_group", "condition_label", "parameter_name", "parameter_unit", "programme_name", "programme_file"):
                    assert v is None or np.isfinite(v), (group, k, v)
    # Heating-rate sweep: hold-phase drift rate increases with heating rate.
    rates = sorted(out["metrics"]["heating_rate"], key=lambda r: r["parameter_value"])
    rate_vals = [r["dz_rate_hold_start_plus_10s_nm_per_s"] for r in rates]
    hold_changes = [r["dz_change_during_hold_nm"] for r in rates]
    rmse = [r["image_rmse_nm"] for r in rates]
    assert rate_vals[0] < rate_vals[1] < rate_vals[2]
    assert hold_changes[0] < hold_changes[1] < hold_changes[2]
    assert rmse[0] > rmse[1] > rmse[2]
    # Hold-duration sweep: metrics differ between cooling / transition / hold windows.
    holds = sorted(out["metrics"]["hold_duration"], key=lambda r: r["parameter_value"])
    assert [h["parameter_value"] for h in holds] == [60.0, 180.0, 300.0, 600.0]
    # With the 128x128 test scan (33.28 s long) every scan starts at 330 s:
    # the 60 s hold is already cooling, while 180/300/600 s holds are still in the
    # identical early-hold thermal state at 330-363 s.  Later programme behaviour
    # still differs (total hold change and peak dz grow with hold duration).
    assert holds[0]["image_rmse_nm"] != pytest.approx(holds[1]["image_rmse_nm"], abs=1.0)
    assert holds[1]["image_rmse_nm"] == pytest.approx(holds[2]["image_rmse_nm"], abs=1e-9)
    assert holds[3]["image_rmse_nm"] == pytest.approx(holds[2]["image_rmse_nm"], abs=1e-9)
    assert holds[0]["dz_change_during_hold_nm"] < holds[1]["dz_change_during_hold_nm"] < holds[2]["dz_change_during_hold_nm"]
    assert holds[3]["dz_peak_abs_nm"] > holds[2]["dz_peak_abs_nm"]
    assert len(out["curves"]) > 500
    assert all(np.isfinite(c["dz_nm"]) for c in out["curves"])


def test_cli_single_run_uses_separate_heldout_programme_and_writes_files(project_root, model_cfg, scan_cfg_light, tmp_path):
    # Light 128x128 scan config with held-out scan start, written only inside the project test temp dir.
    scan_cfg = copy.deepcopy(scan_cfg_light)
    scan_cfg["timing"]["t_start_s"] = 140.0
    scan_cfg["name"] = "cli_test_heldout_scan"
    scan_file = tmp_path / "scan_heldout_test.json"
    scan_file.write_text(json.dumps(scan_cfg), encoding="utf-8")
    out_dir = tmp_path / "heldout_cli"
    cmd = [
        sys.executable, str(project_root / "run.py"),
        "--model-config", str(project_root / "configs" / "model.json"),
        "--programme", str(project_root / "configs" / "programmes" / "heldout.json"),
        "--scan-config", str(scan_file),
        "--out-dir", str(out_dir),
        "--label", "heldout_cli",
        "--time-step-s", "2.0",
    ]
    proc = subprocess.run(cmd, cwd=project_root, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr + "\n" + proc.stdout
    assert "Single run complete: heldout_cli" in proc.stdout
    for name in ("heldout_cli_timeseries.csv", "heldout_cli_sensors.csv", "heldout_cli_summary.json", "heldout_cli_scan_metadata.json"):
        p = out_dir / name
        assert p.exists() and p.stat().st_size > 100, name
    summary = load_json(out_dir / "heldout_cli_summary.json")
    # JSON is strict (no NaN) and records the held-out programme identity.
    assert summary["programme"]["name"] == "heldout_fast_heat_extended_hold"
    assert summary["programme"]["hold_duration_s"] == 360.0
    assert summary["programme"]["hold_temperature_C"] == 40.0
    assert str(summary["source_paths"]["programme"]).replace("\\", "/").endswith("configs/programmes/heldout.json")
    assert summary["status"].startswith("SYNTHETIC_DIGITAL_TWIN")
    assert summary["drift"]["dz_peak_abs_nm"] > 180.0
    assert summary["scan"]["t_start_s"] == 140.0
    assert summary["scan"]["nx"] == 128 and summary["scan"]["ny"] == 128
    assert summary["scan"]["image_rmse_nm"] > 50.0
    # Summary is consistent with an independent in-process simulation of the same pair.
    direct = simulate(model_cfg, project_root / "configs" / "programmes" / "heldout.json", scan_cfg, scan_start_s=140.0, time_step_s=2.0)
    assert summary["drift"]["dz_peak_abs_nm"] == pytest.approx(direct.summary["drift"]["dz_peak_abs_nm"], rel=1e-10)
    assert summary["drift"]["dx_peak_abs_um"] == pytest.approx(direct.summary["drift"]["dx_peak_abs_um"], rel=1e-10)
    assert summary["scan"]["image_rmse_nm"] == pytest.approx(direct.summary["scan"]["image_rmse_nm"], rel=1e-10)
    # Held-out stress is stronger than nominal under the fixed illustrative model.
    nominal = simulate(model_cfg, project_root / "configs" / "programmes" / "nominal.json", scan_cfg_light, time_step_s=2.0)
    assert summary["drift"]["dz_peak_abs_nm"] > nominal.summary["drift"]["dz_peak_abs_nm"]
    assert summary["drift"]["dz_change_during_hold_nm"] > nominal.summary["drift"]["dz_change_during_hold_nm"]


def test_cli_without_arguments_exits_with_error(project_root):
    proc = subprocess.run([sys.executable, str(project_root / "run.py")], cwd=project_root, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 2
    assert "usage:" in proc.stdout.lower() or "usage:" in proc.stderr.lower()
