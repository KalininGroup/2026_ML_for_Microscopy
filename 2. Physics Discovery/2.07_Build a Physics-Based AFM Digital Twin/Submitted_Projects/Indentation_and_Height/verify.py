"""Recompute the depth claims and predict a third scan from the two endpoint scans."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import fmean

from demo import sample
from twin import PID, Probe, Scan, scan_line


def require_close(label, a, b, tol=1e-7):
    if not isclose(a, b, abs_tol=tol, rel_tol=0):
        raise ValueError(f"{label} differs: {a} vs {b} (tolerance {tol})")


def verify(folder: Path):
    card = json.loads((folder / "metrics.json").read_text())
    with (folder / "scans.csv").open() as stream:
        rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader(stream)]
    xs = [row["x_nm"] for row in rows]
    if xs != list(range(0, 805, 5)) or card["pixels"] != len(xs):
        raise ValueError("Expected 161 unique positions, 0–800 nm at 5 nm spacing")

    probe, pid = Probe(**card["probe"]), PID(**card["pid"])
    k = probe.stiffness
    # Predict actual piezo position at a third load without height or modulus.
    mid = 0.5
    checks = {}
    for case in ("slow", "fast", "sticky"):
        settings = card["scans"][f"{case}_low"].copy()
        low = settings["load_nn"]
        high = card["scans"][f"{case}_high"]["load_nn"]
        settings["load_nn"] = mid
        expected = card["results"][case]
        prediction, errors = [], []
        for row in rows:
            zl = row[f"{case}_low_z_nm"]
            zh = row[f"{case}_high_z_nm"]
            slope = (zh - zl + (high - low) / k) / (high ** (2 / 3) - low ** (2 / 3))
            intercept = zl + low / k - slope * low ** (2 / 3)
            require_close(case, intercept, row[f"{case}_recovered_nm"])
            errors.append(intercept - row["surface_nm"])
            prediction.append(intercept + slope * mid ** (2 / 3) - mid / k)
        require_close(case, max(map(abs, errors)), expected["max_abs_error_nm"])
        require_close(case, fmean(e * e for e in errors) ** 0.5, expected["rmse_nm"])
        for load in ("low", "high", "recovered"):
            col = (
                f"{case}_recovered_nm" if load == "recovered" else f"{case}_{load}_z_nm"
            )
            ref = fmean(row[col] for row in rows[:20])
            for start, label in ((40, "insert_nm"), (104, "pit_nm")):
                depth = ref - fmean(row[col] for row in rows[start : start + 17])
                require_close(label, depth, expected[load][label])

        # Use the specimen only to generate the independent third readout.
        adhesion = card["sticky_adhesion_nn"] if case == "sticky" else 0
        actual = scan_line(
            (sample(x, adhesion) for x in xs), Scan(**settings), probe, pid
        )
        diff = [abs(r.z_nm - z) for r, z in zip(actual, prediction, strict=True)]
        checks[case] = {
            "max_third_scan_residual_nm": max(diff),
            "middle_of_insert_residual_nm": diff[48],
        }
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("data"))
    result = verify(parser.parse_args().folder)
    print(json.dumps(result, indent=2))
