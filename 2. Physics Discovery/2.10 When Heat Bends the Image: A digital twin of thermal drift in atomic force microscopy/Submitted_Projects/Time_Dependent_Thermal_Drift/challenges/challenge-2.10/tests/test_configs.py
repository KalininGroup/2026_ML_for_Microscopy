"""Configuration separation, schema and CLI-argument tests."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from thermal_drift.mechanics import DriftModel
from thermal_drift.thermal import Programme, SensorBank, ThermalRCNetwork

PROGRAMME_ALLOWED_KEYS = {"schema_version", "name", "description", "waypoints", "phases", "provenance"}
PROGRAMME_FORBIDDEN_KEYS = {
    "nodes", "capacitances", "capacitance_J_per_K", "conductances_W_per_K", "conductance_W_per_K",
    "thermomechanical_coefficients_um_per_K", "sensors", "ambient_temperature_C", "model", "parameters",
    "weights", "noise_sigma_C", "noise_ar1_rho", "time_constants_s",
}


def _walk_keys(obj):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield k
            yield from _walk_keys(v)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_keys(item)


def _all_programme_files(root: Path) -> list[Path]:
    return sorted((root / "configs" / "programmes").glob("*.json"))


def test_programme_files_contain_only_excitation_not_model_parameters(project_root, model_cfg):
    files = _all_programme_files(project_root)
    assert len(files) >= 9
    for path in files:
        cfg = json.loads(path.read_text(encoding="utf-8"))
        assert set(cfg.keys()) <= PROGRAMME_ALLOWED_KEYS, (path.name, set(cfg.keys()) - PROGRAMME_ALLOWED_KEYS)
        keys = set(_walk_keys(cfg))
        assert not (keys & PROGRAMME_FORBIDDEN_KEYS), (path.name, keys & PROGRAMME_FORBIDDEN_KEYS)
        for wp in cfg["waypoints"]:
            assert set(wp.keys()) == {"time_s", "temperature_C"}
        for ph in cfg["phases"]:
            assert set(ph.keys()) == {"name", "start_s", "end_s"}
    # And the model config holds the model, not a heating programme.
    model_keys = set(model_cfg.keys())
    assert {"nodes", "conductances_W_per_K", "thermomechanical_coefficients_um_per_K", "sensors"} <= model_keys
    assert "waypoints" not in model_keys and "phases" not in model_keys
    assert "waypoints" not in _walk_keys(model_cfg)
    assert model_cfg["metadata"]["calibration"] == "none"
    assert "not fitted" in model_cfg["metadata"]["parameter_status"].lower()


def test_all_programmes_parse_with_valid_hold_phases(project_root, model_cfg):
    ambient = model_cfg["ambient_temperature_C"]
    for path in _all_programme_files(project_root):
        cfg = json.loads(path.read_text(encoding="utf-8"))
        prog = Programme.from_config(cfg, source_path=str(path))
        assert prog.hold_duration_s > 0
        assert np.isclose(prog.temperature_at(prog.hold_start_s), prog.temperature_at(prog.hold_end_s))
        assert np.isclose(prog.temperature_at(prog.t_start_s), ambient)
        # Heat, hold and cool phases exist with matching waypoint temperatures.
        for name in ("heat", "hold", "cool"):
            assert name in prog.phases
        heat_start, heat_end = prog.phases["heat"]
        assert np.isclose(prog.temperature_at(heat_end), prog.temperature_at(prog.hold_start_s))
        cool_start, cool_end = prog.phases["cool"]
        assert np.isclose(prog.temperature_at(cool_start), prog.temperature_at(prog.hold_end_s))
        assert np.isclose(prog.temperature_at(cool_end), ambient)
        # Hold is the unique constant segment of the intended length.
        assert prog.hold_duration_s >= 60.0


def test_heldout_programme_is_distinct_and_kept_out_of_setup(project_root, nominal_cfg, heldout_cfg, sweeps_cfg):
    nom = Programme.from_config(nominal_cfg)
    ho = Programme.from_config(heldout_cfg)
    assert ho.name != nom.name
    # Different heating rate, peak temperature, hold duration and cooling rate.
    def rate(prog, phase):
        a, b = prog.phases[phase]
        temps = prog.temperature_at(np.array([a, b]))
        return float((temps[1] - temps[0]) / (b - a) * 60.0)
    assert np.isclose(rate(nom, "heat"), 3.0)
    assert np.isclose(rate(ho, "heat"), 5.0)
    assert np.isclose(rate(nom, "cool"), -3.0)
    assert np.isclose(rate(ho, "cool"), -2.5)
    assert np.isclose(nom.temperature_at(nom.hold_start_s), 37.0)
    assert np.isclose(ho.temperature_at(ho.hold_start_s), 40.0)
    assert np.isclose(nom.hold_duration_s, 300.0)
    assert np.isclose(ho.hold_duration_s, 360.0)
    # Held-out provenance and isolation from sweeps/model setup.
    assert heldout_cfg["provenance"]["selected_using_model_parameters"] is False
    assert "held-out" in heldout_cfg["provenance"]["role"].lower() or "held-out" in heldout_cfg["provenance"]["role"].lower()
    sweep_text = json.dumps(sweeps_cfg).lower()
    assert "heldout" not in sweep_text and "held-out" not in sweep_text
    for cond in [c for g in sweeps_cfg.values() if isinstance(g, dict) and "conditions" in g for c in g["conditions"]]:
        assert "heldout" not in cond["programme"].lower()
    model_meta = json.loads((project_root / "configs" / "model.json").read_text(encoding="utf-8"))["metadata"]
    assert "a priori" in json.dumps(model_meta).lower()


def test_sweep_conditions_match_declared_parameter_values(project_root, sweeps_cfg, model_cfg):
    scan_cfg = json.loads((project_root / "configs" / "scan_sweep.json").read_text(encoding="utf-8"))
    nx, ny = scan_cfg["grid"]["nx"], scan_cfg["grid"]["ny"]
    line_time = nx * scan_cfg["timing"]["pixel_dwell_s"] + scan_cfg["timing"]["flyback_s"]
    total_scan = ny * line_time
    rates = []
    holds = []
    for group_name in ("heating_rate", "hold_duration"):
        group = sweeps_cfg[group_name]
        for cond in group["conditions"]:
            path = project_root / cond["programme"]
            assert path.exists()
            prog = Programme.from_config(json.loads(path.read_text(encoding="utf-8")), source_path=str(path))
            if group_name == "heating_rate":
                a, b = prog.phases["heat"]
                T = prog.temperature_at(np.array([a, b]))
                rate = float((T[1] - T[0]) / (b - a) * 60.0)
                assert np.isclose(rate, cond["value"], atol=1e-9)
                assert np.isclose(prog.hold_duration_s, 300.0)
                scan_start = prog.hold_start_s + group["scan_start_offset_s"]
                rates.append((cond["value"], prog.hold_start_s, rate, prog.hold_duration_s))
            else:
                assert np.isclose(prog.hold_duration_s, cond["value"], atol=1e-9)
                assert np.isclose(prog.temperature_at(prog.hold_start_s), 37.0)
                scan_start = group["scan_start_s"]
                holds.append((cond["value"], prog.hold_start_s, prog.hold_end_s))
            # Every sweep scan fits inside the programme horizon.
            assert scan_start >= prog.t_start_s
            assert scan_start + total_scan <= prog.t_end_s + 1e-9
    assert [r[0] for r in rates] == [1.5, 3.0, 6.0]
    assert [h[0] for h in holds] == [60.0, 180.0, 300.0, 600.0]
    # Larger hold durations move the hold end later for the same fixed scan start.
    assert all(holds[i][2] < holds[i + 1][2] for i in range(len(holds) - 1))
    # Single-factor design: hold-duration files share the same heating/cooling ramp.
    assert len({(h[1],) for h in holds}) == 1
    assert all(np.isclose(h[1], 240.0) for h in holds)


def test_configuration_validation_errors(model_cfg, nominal_cfg):
    # Negative capacitance.
    bad = copy.deepcopy(model_cfg)
    bad["nodes"][0]["capacitance_J_per_K"] = -1.0
    with pytest.raises(ValueError):
        ThermalRCNetwork.from_config(bad)
    # Missing internal conductance.
    bad = copy.deepcopy(model_cfg)
    del bad["conductances_W_per_K"]["stage_holder"]
    with pytest.raises(ValueError):
        ThermalRCNetwork.from_config(bad)
    # Sensor weights not summing to one / too many channels.
    bad = copy.deepcopy(model_cfg)
    bad["sensors"]["channels"][0]["weights"]["stage"] += 0.2
    net = ThermalRCNetwork.from_config(model_cfg)
    with pytest.raises(ValueError):
        SensorBank.from_config(bad, net.node_ids, model_cfg["ambient_temperature_C"])
    bad = copy.deepcopy(model_cfg)
    ch = bad["sensors"]["channels"][0]
    bad["sensors"]["channels"] = [copy.deepcopy(ch) for _ in range(5)]
    with pytest.raises(ValueError):
        SensorBank.from_config(bad, net.node_ids, model_cfg["ambient_temperature_C"])
    # Missing thermomechanical axis.
    bad = copy.deepcopy(model_cfg)
    del bad["thermomechanical_coefficients_um_per_K"]["z"]
    with pytest.raises(ValueError):
        DriftModel.from_config(bad, net.node_ids)
    # Hold phase end not aligned with a programme waypoint.
    bad = copy.deepcopy(nominal_cfg)
    bad["waypoints"] = [w for w in bad["waypoints"] if abs(w["time_s"] - 540.0) > 1e-9]
    with pytest.raises(ValueError):
        Programme.from_config(bad)
    # Non-increasing waypoint times.
    bad = copy.deepcopy(nominal_cfg)
    bad["waypoints"][2]["time_s"] = bad["waypoints"][1]["time_s"]
    with pytest.raises(ValueError):
        Programme.from_config(bad)
    # Constant temperature across the declared hold is required.
    bad = copy.deepcopy(nominal_cfg)
    for w in bad["waypoints"]:
        if abs(w["time_s"] - 540.0) < 1e-9:
            w["temperature_C"] = 38.0
    with pytest.raises(ValueError):
        Programme.from_config(bad)


def test_cli_parser_accepts_model_and_programme_independently(project_root):
    import sys

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from run import build_parser

    parser = build_parser()
    a = parser.parse_args(["--model-config", "m.json", "--programme", "p.json", "--out-dir", "out"])
    assert a.model_config == "m.json" and a.programme == "p.json" and a.out_dir == "out" and not a.all
    b = parser.parse_args(["--programme", "p.json", "--model-config", "m.json"])
    assert b.model_config == "m.json" and b.programme == "p.json"
    c = parser.parse_args(["--all"])
    assert c.all is True and c.model_config is None and c.programme is None
    d = parser.parse_args(["--model-config", "m.json", "--programme", "p.json", "--scan-config", "s.json", "--scan-start-s", "25", "--plot"])
    assert d.scan_config == "s.json" and d.scan_start_s == 25.0 and d.plot is True
    with pytest.raises(SystemExit):
        parser.parse_args(["--unknown-flag"])
