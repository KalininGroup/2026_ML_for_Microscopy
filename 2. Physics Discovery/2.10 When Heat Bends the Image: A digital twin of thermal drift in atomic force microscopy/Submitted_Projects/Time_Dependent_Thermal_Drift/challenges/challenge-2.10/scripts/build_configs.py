"""Generate programme, scan-variant and sweep configs from declarative definitions.

Run from the project root:  python scripts/build_configs.py
This script only writes files under configs/.  The generated JSON files are
committed so the pipeline does not need to regenerate them.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"
PROGRAMMES = CONFIGS / "programmes"


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def waypoints(points):
    return [{"time_s": float(t), "temperature_C": float(T)} for t, T in points]


def phases(heat_end, hold_end, cool_end, end):
    return [
        {"name": "heat", "start_s": 0.0, "end_s": float(heat_end)},
        {"name": "hold", "start_s": float(heat_end), "end_s": float(hold_end)},
        {"name": "cool", "start_s": float(hold_end), "end_s": float(cool_end)},
        {"name": "settle", "start_s": float(cool_end), "end_s": float(end)},
    ]


def programme(name, description, points, ph, provenance):
    return {
        "schema_version": "1.0",
        "name": name,
        "description": description,
        "waypoints": waypoints(points),
        "phases": ph,
        "provenance": provenance,
    }


def main() -> None:
    scan = json.loads((CONFIGS / "scan.json").read_text(encoding="utf-8"))
    heldout_scan = copy.deepcopy(scan)
    heldout_scan["name"] = "heldout_scan_256"
    heldout_scan["description"] = (
        "Trace-only 256x256 scan spanning late heating and early plateau "
        "(t = 140 to 272.096 s) of the held-out programme. Same raster grid, "
        "timing and synthetic reference surface as scan.json; only t_start_s differs."
    )
    heldout_scan["timing"]["t_start_s"] = 140.0
    write_json(CONFIGS / "scan_heldout.json", heldout_scan)

    sweep_scan = copy.deepcopy(scan)
    sweep_scan["name"] = "sweep_scan_256"
    sweep_scan["description"] = (
        "Trace-only 256x256 scan template for sweep conditions. t_start_s is "
        "overridden for each sweep condition by the rules in configs/sweeps.json; "
        "grid, timing and reference surface are identical to scan.json."
    )
    sweep_scan["timing"]["t_start_s"] = 0.0
    write_json(CONFIGS / "scan_sweep.json", sweep_scan)

    programmes = {}
    programmes["nominal"] = programme(
        "nominal_heat_hold_cool",
        "Nominal illustrative programme: heat 25->37 C at 3 C/min (0-240 s), "
        "hold 37 C for 300 s (240-540 s), cool at 3 C/min (540-780 s), settle to 1020 s. "
        "Used for the primary nominal run.",
        [(0, 25), (240, 37), (540, 37), (780, 25), (1020, 25)],
        phases(240, 540, 780, 1020),
        {
            "role": "nominal demonstration programme",
            "note": "All model parameters were fixed as illustrative assumptions before running any programme; no fitting or calibration was performed.",
        },
    )
    programmes["heldout"] = programme(
        "heldout_fast_heat_extended_hold",
        "Held-out programme kept separate from model setup: heat 25->40 C at 5 C/min "
        "(0-180 s), hold 40 C for 360 s (180-540 s), cool at 2.5 C/min (540-900 s), settle to 1080 s. "
        "Evaluated only as a separate run.",
        [(0, 25), (180, 40), (540, 40), (900, 25), (1080, 25)],
        phases(180, 540, 900, 1080),
        {
            "role": "held-out evaluation programme",
            "selected_using_model_parameters": False,
            "note": "No model parameter was fitted, tuned or selected using this file. It differs in heating rate, peak temperature, hold duration and cooling rate from the nominal programme.",
        },
    )

    for tag, rate, heat_end in [("1p5", 1.5, 480), ("3p0", 3.0, 240), ("6p0", 6.0, 120)]:
        hold_end = heat_end + 300
        cool_end = hold_end + 240
        end = cool_end + 180
        rate_label = f"{rate:.1f}"
        programmes[f"sweep_rate_{tag}"] = programme(
            f"sweep_heating_rate_{tag.replace('p', '_')}",
            f"Heating-rate sweep: 25->37 C at {rate_label} C/min, hold 300 s, cool at 3 C/min, settle 180 s.",
            [(0, 25), (heat_end, 37), (hold_end, 37), (cool_end, 25), (end, 25)],
            phases(heat_end, hold_end, cool_end, end),
            {
                "role": "heating-rate sweep condition",
                "sweep_group": "heating_rate",
                "parameter_value_C_per_min": rate,
                "note": "Fixed 12 K step, 300 s hold and 3 C/min cooling isolate the heating-rate effect.",
            },
        )

    for tag, hold_duration in [("060", 60), ("180", 180), ("300", 300), ("600", 600)]:
        heat_end = 240
        hold_end = heat_end + hold_duration
        cool_end = hold_end + 240
        end = cool_end + 180
        programmes[f"sweep_hold_{tag}"] = programme(
            f"sweep_hold_duration_{hold_duration}s",
            f"Hold-duration sweep: heat 25->37 C at 3 C/min (0-240 s), hold for {hold_duration} s, cool at 3 C/min, settle 180 s.",
            [(0, 25), (heat_end, 37), (hold_end, 37), (cool_end, 25), (end, 25)],
            phases(heat_end, hold_end, cool_end, end),
            {
                "role": "hold-duration sweep condition",
                "sweep_group": "hold_duration",
                "parameter_value_s": hold_duration,
                "note": "Fixed 3 C/min heating and cooling and fixed hold temperature isolate the hold-duration effect.",
            },
        )

    for name, cfg in programmes.items():
        write_json(PROGRAMMES / f"{name}.json", cfg)

    sweeps = {
        "schema_version": "1.0",
        "description": (
            "Heating-rate and hold-duration sweeps. Programme files live in "
            "configs/programmes and are independent of configs/model.json. Sweep "
            "scans use configs/scan_sweep.json with t_start_s set by scan_start_rule."
        ),
        "heating_rate": {
            "parameter_name": "heating_rate_C_per_min",
            "parameter_unit": "C/min",
            "description": (
                "Heat 25->37 C at 1.5, 3.0 or 6.0 C/min; hold 300 s; cool at 3 C/min. "
                "Scan starts 5 s after hold onset so every scan samples the early plateau."
            ),
            "scan_start_rule": "hold_start_plus",
            "scan_start_offset_s": 5.0,
            "conditions": [
                {"label": "1.5 C/min", "value": 1.5, "programme": "configs/programmes/sweep_rate_1p5.json"},
                {"label": "3.0 C/min", "value": 3.0, "programme": "configs/programmes/sweep_rate_3p0.json"},
                {"label": "6.0 C/min", "value": 6.0, "programme": "configs/programmes/sweep_rate_6p0.json"},
            ],
        },
        "hold_duration": {
            "parameter_name": "hold_duration_s",
            "parameter_unit": "s",
            "description": (
                "Heat 25->37 C at 3 C/min; hold for 60, 180, 300 or 600 s; cool at 3 C/min. "
                "The same absolute scan window starts at 330 s for every condition, so images "
                "sample cooling (60 s hold), the hold-to-cool transition (180 s), or mid/late "
                "hold (300/600 s)."
            ),
            "scan_start_rule": "absolute",
            "scan_start_s": 330.0,
            "conditions": [
                {"label": "60 s", "value": 60, "programme": "configs/programmes/sweep_hold_060.json"},
                {"label": "180 s", "value": 180, "programme": "configs/programmes/sweep_hold_180.json"},
                {"label": "300 s", "value": 300, "programme": "configs/programmes/sweep_hold_300.json"},
                {"label": "600 s", "value": 600, "programme": "configs/programmes/sweep_hold_600.json"},
            ],
        },
    }
    write_json(CONFIGS / "sweeps.json", sweeps)
    print("Wrote scan variants, sweeps.json and", len(programmes), "programme files.")


if __name__ == "__main__":
    main()
