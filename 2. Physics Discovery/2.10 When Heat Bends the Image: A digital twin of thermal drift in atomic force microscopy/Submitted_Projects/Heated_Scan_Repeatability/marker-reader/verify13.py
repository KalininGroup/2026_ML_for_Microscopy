"""Offline deterministic replay of six archived observations and clock checks."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile

if __name__ == "__main__":
    for lib in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR"):
        os.environ[lib + "_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    sys.dont_write_bytecode = True

import numpy as np

import study13 as cli
import verify as historical
from markercheck import engine, protocol, study13
from markercheck.protocol import require


def _cli(*args, status=0):
    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        code = cli.main([*map(str, args), "--json"])
    answer = json.loads(stream.getvalue())
    require(code == status, str(answer))
    return answer


def _clock_checks():
    cut = study13.RULE.threshold
    require(not engine._above(cut, cut) and engine._above(np.nextafter(cut, np.inf), cut),
            "13B uses a strict cutoff")
    for program in protocol.PROGRAMS:
        for event in protocol.ANNOUNCEMENTS:
            summary = study13.schedule(program, event)
            warm, first, second = summary["visits"]
            special = event == 144
            require([x["sample_count"] for x in summary["visits"]] == [961, 496, 465],
                    "Changed marker budget")
            require(warm["release_s"] == 89 and first["after_rows"] == (49 if special else 62)
                    and second["after_rows"] == 108, "Changed public clock")
            for v, issue, row in ((first, 163.1 if special else 179.1, 52 if special else 65),
                                  (second, 241.1, 111)):
                require(v["issue_s"] == issue and v["last_sensor_s"] == int(issue)-1
                        and v["next_row_after_2s"] == row, "Wrong cutoff or response row")
                require(v["remaining_specimen_addresses_from_next_row"] == 128*(128-row),
                        "Response address count failed")
                require(v["wall_time_gate_available"], "No scheduled response opportunity")
            np.testing.assert_allclose(
                [second["seconds_from_next_row_to_last_sample"], second["trace_dwell_from_next_row_s"],
                 second["extra_delay_before_losing_next_row_s"]],
                [20.5770263671875, 18.38125, .18125], rtol=0., atol=1.e-10)
            packet = study13.packet_grid(program, event, 1)
            require(packet["sensor_K"].shape == (first["release_s"], 4)
                    and packet["marker_nm"].shape == (1457,), "One-look input size changed")


def audit():
    registry = dict(protocol.RULES)
    _clock_checks()
    study13.schedule("cool", 144, preload=True)
    require(protocol.RULES == registry, "A historical profile was changed")
    with tempfile.TemporaryDirectory(prefix="afm-reader-") as tmp:
        dest = Path(tmp) / "copy"
        for key in ("D", "E", "F"):
            args = ("--export-csv", dest) if key == "E" else ()
            full = _cli("--demo", key, *args)
            print(key, " maximum observed score difference", full["maximum_score_difference"])
            require(full["profile"] == "13B" and full["threshold"] == 1.5914525133804835,
                    "Wrong active profile")
            expected = {"D": None, "E": 163.1, "F": 179.1}
            require(full["first_alert_s"] == expected[key], "First warning changed")
            record = study13.load(cli.EXAMPLES / (key+".npz"))
            first = study13.prefix(record, 1)
            past = study13.advise(first)
            require(past["looks"] == full["looks"][:1], "A future view changed the first decision")
            require(len(first["marker_nm"]) == 1457 and len(first["sensor_K"])
                    == (179 if key == "F" else 163), "Future data in first measurement")
            require(len(record["marker_nm"]) == 1922 and len(record["sensor_K"]) == 241,
                    "Complete prefix length changed")
            require("0.06 nm/s" in full["applicability"], "Missing slower-rate caveat")
            if key == "E":
                require(_cli(dest)["looks"] == full["looks"], "CSV round trip changed the result")
                damaged = record["marker_nm"].copy()
                damaged[1457:] = 0.
                bad = study13.advise(dict(record, marker_nm=damaged))
                require(bad["status"] == "REFUSED" and bad["first_alert_s"] == 163.1,
                        "Later failed fit retracted a previous warning")
            for replacement in ({"announcement_s": 144 if key == "F" else 168},
                                {"profile": "12B"}, {"unexpected": True},
                                {"release_s": [89, 178, 255]},
                                {"sensor_K": record["sensor_K"][:-1]}):
                refused = study13.advise(dict(record, **replacement))
                require(refused["status"] == "REFUSED" and not refused["looks"],
                        "Accepted mismatched flow, metadata or timestamps")
        blank = Path(tmp) / "blank"
        _cli("--template", blank, "--looks", 1, "--program", "hold", "--announcement", 144)
        require(_cli(blank, status=2)["status"] == "REFUSED", "Blank form accepted")
        require(_cli(cli.EXAMPLES / "A.npz", status=2)["status"] == "REFUSED",
                "A 12B packet entered the 13B reader")
    require(protocol.RULES == registry, "13B leaked into the original registry")
    print("PASS  •  13B releases, action windows, archived scores, input rejection and clock isolation")
    historical.audit()


if __name__ == "__main__":
    audit()
