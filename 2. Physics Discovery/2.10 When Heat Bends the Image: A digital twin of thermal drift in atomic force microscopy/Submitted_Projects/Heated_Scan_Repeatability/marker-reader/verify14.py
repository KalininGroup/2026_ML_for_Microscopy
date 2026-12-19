"""Check the signed Study 14B recordings, public timing and legacy files offline."""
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

import study14 as cli
from markercheck import engine, protocol, study14
from markercheck.protocol import checked, require


def command(*args, code=0):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        result = cli.main([*map(str, args), "--json"])
    report = json.loads(out.getvalue())
    require(result == code, str(report))
    return report


def legacy_integrity():
    root = cli.EXAMPLES.parent
    manifest = checked(root / "SHA256SUMS13",
                       "f674ba5645f559b58609f1063e665fb56bc223bab312d67ac3c821687989b778")
    for record in manifest.decode().splitlines():
        digest, name = record.split(maxsplit=1)
        checked(root / name, digest)


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=0., atol=1.e-10)


def clock_checks():
    # Independent reconstruction from the 272 s budget and the listed marker
    # lines. Neither the path constructor nor its delay helper computes these.
    order = ((0, 4, 8, 12, 16, 20, 24, 28, 30, 26, 22, 18, 14, 10, 6, 2),
             (1, 5, 9, 13, 17, 21, 25, 29, 27, 23, 19, 15, 11, 7, 3))
    addresses = [np.arange(961)]
    for band in order:
        addresses.append(np.asarray([31*r + (30-j if k % 2 else j)
                                     for k, r in enumerate(band) for j in range(31)]))
    slot = 4./961.
    period = (272.-104.-16.)/128.
    cut = study14.RULE.threshold
    require(not engine._above(cut, cut) and engine._above(np.nextafter(cut, np.inf), cut),
            "The strict threshold changed")
    for program in protocol.PROGRAMS:
        for ann in protocol.ANNOUNCEMENTS:
            first = 50 if ann == 144 else 62
            starts = (82., 98.+first*period, 104.+107*period+496*slot)
            grid = study14.packet_grid(program, ann)
            summary = study14.schedule(program, ann)
            times = []
            for count, t0, begin in zip((961, 496, 465), starts, (None, 148, 133)):
                stamps = t0+(np.arange(count)+.5)*slot
                if begin is not None:
                    increments = np.zeros(count)
                    increments[begin:begin+200] = .010
                    stamps += np.cumsum(increments)
                times.append(stamps)
            close(grid["marker_time_s"], np.concatenate(times))
            require(np.array_equal(grid["marker_address"], np.concatenate(addresses)), "Wrong route")
            require(grid["release_s"].tolist() == [89, 165 if ann == 144 else 179, 241],
                    "Wrong thermal release")
            a, b = summary["visits"][1:]
            require(a["after_rows"] == first and b["after_rows"] == 107
                    and a["next_row_after_2s"] == (54 if ann == 144 else 65)
                    and b["next_row_after_2s"] == 111, "Incorrect action row")
            for item in (a, b):
                require(item["extended_intervals"] == 200, "Expected 200 delayed intervals")
                close(item["max_interval_ms"], 1000*(slot+.010))
                close(item["max_step_nm"], 89.6)
            close(summary["specimen_trace_s"], 134.4)
            close(summary["in_scan_marker_travel_um"], 23.3408)
            close([b["next_row_start_s"], b["seconds_from_next_row_to_last_sample"],
                   b["trace_from_next_row_s"], b["wall_margin_above_20s_s"],
                   b["additional_delay_before_losing_row_s"], b["wall_if_one_row_later_s"]],
                  [243.8125, 20.0458984375, 17.85, .0458984375, .7125, 18.8583984375])
            require(b["addresses_from_next_row"] == 2176, "Wrong remaining addresses")


def audit():
    legacy_integrity()
    registry = dict(protocol.RULES)
    clock_checks()
    with tempfile.TemporaryDirectory(prefix="reader14-") as tmp:
        dest = Path(tmp) / "measured"
        for key in ("G", "H", "I"):
            export = ("--export-csv", dest) if key == "H" else ()
            result = command("--demo", key, *export)
            print(key, "max score, XYZ (nm), rate (nm/s) differences",
                  result["maximum_score_difference"], result["maximum_position_difference_nm"],
                  result["maximum_rate_difference_nm_per_s"])
            require(result["profile"] == "14B" and result["policy"] == "cap2/fusion"
                    and result["threshold"] == 1.4855619804753086, "Wrong operating point")
            require(result["first_alert_s"] == (None if key == "G" else 179.1),
                    "Changed first alert")
            require(result["archived_clock_match"] and "restart" in result["restart_risk"].lower(),
                    "Clock evidence or restart warning missing")
            data = study14.load(cli.EXAMPLES / (key+".npz"))
            first = study14.prefix(data, 1)
            require(first["marker_nm"].shape == (1457,) and first["sensor_K"].shape == (179, 4),
                    "A later observation entered a prefix")
            past = study14.advise(first)
            require(past["looks"] == result["looks"][:1], "Future data changed an earlier score")
            if key == "H":
                require(command(dest)["looks"] == result["looks"], "CSV round trip changed decisions")
                modified = data["marker_nm"].copy()
                modified[1457:] = 0.
                rejected = study14.advise(dict(data, marker_nm=modified))
                require(rejected["status"] == "REFUSED" and rejected["first_alert_s"] == 179.1
                        and rejected["looks"] == past["looks"], "Lost warning at a failed later fit")
        wrong = data["marker_address"].copy()
        wrong[961], wrong[962] = int(wrong[962]), int(wrong[961])
        uniform = data["marker_time_s"].copy()
        uniform[961:1457] = np.linspace(uniform[961], uniform[1456], 496)
        for change in ({"marker_address": wrong}, {"marker_time_s": uniform},
                       {"announcement_s": 144}, {"release_s": [89, 179, 242]},
                       {"pitch_nm": 16.}, {"profile": "13B"}, {"unexpected": True},
                       {"sensor_K": data["sensor_K"][:-1]}, {"sensor_time_s": np.arange(242)},
                       {"survey_nm": np.full((31, 31), np.nan)}):
            bad = study14.advise(dict(data, **change))
            require(bad["status"] == "REFUSED" and not bad["looks"], "Invalid packet accepted")
        blank = Path(tmp) / "blank"
        command("--template", blank, "--program", "hold", "--announcement", 144, "--looks", 1)
        require(command(blank, code=2)["status"] == "REFUSED", "Accepted a blank template")
        for key in ("A", "D"):
            require(command(cli.EXAMPLES/(key+".npz"), code=2)["status"] == "REFUSED",
                    "An earlier clock entered the new detector")
    require(protocol.RULES == registry, "The historical registry changed")
    print("PASS  •  historical files, all 12 schedule combinations, positions, evidence, "
          "first alerts, CSV, missing readings and row margins")


if __name__ == "__main__":
    audit()
