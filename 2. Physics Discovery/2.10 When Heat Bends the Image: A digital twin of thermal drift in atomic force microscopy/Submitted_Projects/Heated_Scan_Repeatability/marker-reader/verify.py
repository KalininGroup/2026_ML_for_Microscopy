"""Deterministic packet, chronology and frozen-score checks. No training or studies."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import time

if __name__ == "__main__":
    for lib in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR"):
        os.environ[lib + "_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    sys.dont_write_bytecode = True

import numpy as np

import reader
from markercheck import advise, load, prefix, Refusal
from markercheck.engine import _above
from markercheck.protocol import PROGRAMS, ANNOUNCEMENTS, RULES, clock, require


def command(*args, status=0):
    stdout = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        code = reader.main([*map(str, args), "--json"])
    report = json.loads(stdout.getvalue())
    require(code == status, str(report))
    return report


def audit():
    # Every arithmetic check uses signed source records or deliberately invalid
    # input metadata. No unobserved values are drawn or simulated.
    with tempfile.TemporaryDirectory(prefix="afm-packets-") as tmp:
        dest = Path(tmp) / "record"
        begin = time.perf_counter()
        result = command("--demo", "C", "--export-csv", dest)
        print("C  maximum observed score difference", result["maximum_score_difference"])
        print("First call including dependency loading and CSV export, ms",
              round(1000*(time.perf_counter()-begin), 3))
        packet = load(reader.EXAMPLES / "C.npz")
        csv_packet = load(dest)
        for k, value in packet.items():
            require(np.array_equal(value, csv_packet[k]), f"CSV field changed: {k}")
        start = time.perf_counter()
        csv_report = command(dest)
        print("CSV example including validation, ms", round(1000*(time.perf_counter()-start), 3))
        require(csv_report["looks"] == result["looks"], "CSV and NPZ scores differ")
        command("--demo", "C", "--export-csv", dest, status=2)
        blank = Path(tmp) / "forms"
        command("--template", blank, "--program", "ramp", "--announcement", 168, "--looks", 1)
        require(command(blank, status=2)["status"] == "REFUSED", "Accepted an empty form")
        for key in ("A", "B"):
            full = command("--demo", key)
            print(key, " maximum observed score difference", full["maximum_score_difference"])
            data = load(reader.EXAMPLES / (key+".npz"))
            one = prefix(data, 1)
            require(len(one["sensor_K"]) == 178 and len(one["marker_nm"]) == 1457,
                    "First release received future data")
            past = advise(one)
            require(past["looks"] == full["looks"][:1], "Later data changed the earlier look")
            require(past["looks"][0]["issue_s"] == 178.1 and full["looks"][1]["issue_s"] == 255.1,
                    "Unexpected processing latency")
        # A failed later fit must not silently clear the alert already issued.
        altered = data["marker_nm"].copy()
        altered[1457:] = 0.
        bad = advise(dict(data, marker_nm=altered))
        require(bad["status"] == "REFUSED" and bad["first_alert_s"] == full["first_alert_s"]
                and bad["looks"] == past["looks"], "Lost the earlier alert on a later invalid fit")
        swapped = data["marker_address"].copy()
        swapped[961:963] = swapped[961:963][::-1]
        cases = (
            {"unexpected": 0}, {"program": "unknown"}, {"profile": "unsupported"},
            {"pitch_nm": 22.5}, {"announcement_s": 149}, {"survey_nm": np.zeros((31, 31))},
            {"survey_nm": np.zeros((31, 31), dtype=object)},
            {"marker_address": swapped}, {"marker_time_s": data["marker_time_s"] + .001},
            {"marker_nm": data["marker_nm"][:-1]}, {"release_s": [89, 178, 254]},
            {"sensor_K": data["sensor_K"][:, :3]},
            {"sensor_K": np.full(data["sensor_K"].shape, np.nan)},
            {"sensor_time_s": data["sensor_time_s"][::-1]},
            {"sensor_K": np.vstack((data["sensor_K"], data["sensor_K"][-1]))},
        )
        for case in cases:
            answer = advise(dict(data, **case))
            require(answer["status"] == "REFUSED" and not answer["looks"],
                    f"Failed to reject {next(iter(case))}")
        supplied = Path(tmp) / "unknown.npz"
        np.savez(supplied, **data, extra=np.asarray(0))
        try:
            load(supplied)
        except Refusal:
            pass
        else:
            raise Refusal("Accepted unrecognized archive data")
        require(command(supplied, status=2)["status"] == "REFUSED", "Unrecognized input status")
    for case, rule in RULES.items():
        require(not _above(rule.threshold, rule.threshold)
                and _above(np.nextafter(rule.threshold, np.inf), rule.threshold),
                "The strict threshold changed")
        for code in PROGRAMS:
            for event in ANNOUNCEMENTS:
                plan = clock(case, code, event)
                require(plan.path.check().shape == (128, 128), "Invalid schedule")
                require(plan.releases[0] == 89, "Unexpected warm timing")
    print("PASS  •  three recorded examples, prefix isolation, strict cutoffs, first alerts, "
          "invalid inputs, CSV round trip and release clocks")


if __name__ == "__main__":
    audit()
