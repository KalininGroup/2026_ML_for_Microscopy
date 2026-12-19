"""Run the paired scan experiment and save raw end-of-pixel observations."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from twin import PID, Probe, Scan, Site, scan_line, unloaded_height

X = range(0, 805, 5)
LOW, HIGH = 0.125, 1.0  # nN


def sample(x_nm, adhesion_nn=0.0):
    # A compliant, flush insert and a pit of the surrounding hard material.
    return Site(
        -1.0 if 480 <= x_nm < 640 else 0.0,
        0.1 if 160 <= x_nm < 320 else 1.0,
        adhesion_nn,
    )


def depths(values):
    ref = mean(v for x, v in zip(X, values) if x < 100)
    return {
        label: ref - mean(v for x, v in zip(X, values) if abs(x - mid) <= 40)
        for label, mid in (("insert_nm", 240), ("pit_nm", 560))
    }


def experiment(out, steps=96):
    out.mkdir(exist_ok=True, parents=True)
    runs = {}
    specs = {}
    for name, cycles, adhesion in (
        ("slow", 24, 0.0),
        ("fast", 1, 0.0),
        ("sticky", 24, 0.25),
    ):
        sites = [sample(x, adhesion) for x in X]
        for label, load in (("low", LOW), ("high", HIGH)):
            scan = Scan(load_nn=load, cycles_per_pixel=cycles, steps_per_cycle=steps)
            key = name + "_" + label
            runs[key] = scan_line(sites, scan)
            specs[key] = asdict(scan)
            if name == "fast" and label == "high":
                runs["reverse_high"] = scan_line(reversed(sites), scan)[::-1]
                specs["reverse_high"] = asdict(scan)
    tapping = Scan(mode="tapping", steps_per_cycle=steps)
    runs["tapping"] = scan_line(map(sample, X), tapping)
    specs["tapping"] = asdict(tapping)
    readings = {}
    for key, values in runs.items():
        for field, column in zip(values[0]._fields, zip(*values)):
            if field != "phase_lag_deg" or key == "tapping":
                readings[key + "_" + field] = column
    summary = {}
    for name in ("slow", "fast", "sticky"):
        lo, hi = (readings[f"{name}_{load}_z_nm"] for load in ("low", "high"))
        est = [unloaded_height(a, b, LOW, HIGH) for a, b in zip(lo, hi)]
        readings[name + "_recovered_nm"] = est
        errors = [z - sample(x).height_nm for x, z in zip(X, est)]
        summary[name] = {
            "low": depths(lo),
            "high": depths(hi),
            "recovered": depths(est),
            "max_abs_error_nm": max(map(abs, errors)),
            "rmse_nm": mean(e * e for e in errors) ** 0.5,
        }
    summary["fast"]["max_trace_retrace_difference_nm"] = max(
        abs(a - b)
        for a, b in zip(readings["fast_high_z_nm"], readings["reverse_high_z_nm"])
    )
    summary["tapping"] = {
        "apparent": depths(readings["tapping_z_nm"]),
        "phase_deg_hard_soft": [runs["tapping"][i].phase_lag_deg for i in (16, 48)],
        "amplitude_nm_hard_soft": [runs["tapping"][i].amplitude_nm for i in (16, 48)],
    }
    with (out / "scans.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["x_nm", "surface_nm", "modulus_gpa", *readings])
        for x, row in zip(X, zip(*readings.values())):
            writer.writerow([x, sample(x).height_nm, sample(x).modulus_gpa, *row])
    record = {
        "probe": asdict(Probe()),
        "pid": asdict(PID()),
        "scans": specs,
        "sticky_adhesion_nn": 0.25,
        "pixels": len(X),
        "results": summary,
    }
    (out / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("replay"))
    parser.add_argument("--steps", type=int, default=96, help="RK4 steps per cycle")
    args = parser.parse_args()
    print(json.dumps(experiment(args.out, args.steps)["results"], indent=2))
