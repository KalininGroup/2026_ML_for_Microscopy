"""Primary AFM marker check. Study 14B cap2/fusion, offline simulated calibration only."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    import os
    for lib in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR"):
        os.environ[lib + "_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    sys.dont_write_bytecode = True

from markercheck import Refusal, study14, write_csv
from markercheck.engine import refusal
from markercheck.protocol import ANNOUNCEMENTS, PROGRAMS, checked, require


EXAMPLES = Path(__file__).resolve().parent / "examples"
CHECKS_SHA = "d762b5eeaad54dddc316e405666c2695c055e59092dcedf6abcb536c53efc7d3"
POSITIONS_SHA = "c26c2fd6e7475fc5475c215e2632e85b2cf5781f239239ed6fbf6b1d58351bb0"


def _verify(case, report):
    """The archived answers are opened only after all requested scores are final."""
    checks = json.loads(checked(EXAMPLES / "checks14.json", CHECKS_SHA))[case]
    checked(EXAMPLES / (case+".npz"), checks["sha256"])
    errors = [abs(row["evidence"]-checks["scores"][j]) for j, row in enumerate(report["looks"])]
    require(errors and max(errors) <= 1.e-8, "14B score disagrees with archived evidence")
    saved = json.loads(checked(EXAMPLES / "positions14.json", POSITIONS_SHA))["records"][case]
    positions, rates = [], []
    for j, row in enumerate(report["looks"]):
        positions.extend(abs(a-b) for a, b in zip(row["marker_xyz_relative_to_survey_nm"],
                                                    saved["xyz_nm"][j], strict=True))
        rates.append(abs(row["signed_rate_nm_per_s"]-saved["rate_nm_s"][j]))
        require(row["release_s"] == saved["release"][j]
                and row["next_row_after_2s"] == saved["next_row"][j]
                and abs(row["center_s"] - saved["center_s"][j]) <= 1.e-10
                and abs(row["seconds_from_next_row_to_last_sample"]-saved["lead"][j]) <= 1.e-10,
                "14B marker center, release or response clock mismatch")
    require(max(positions) <= 1.e-8 and max(rates) <= 1.e-9,
            "14B fitted position or rate disagrees with the archived value")
    require(abs(report["in_scan_marker_travel_um"]-saved["distance_um"]) <= 1.e-10
            and abs(report["trace_per_line_s"]-saved["width_s"]) <= 1.e-10
            and abs(report["last_specimen_sample_s"]-saved["last_sample_s"]) <= 1.e-10,
            "14B marker path or trace timing mismatch")
    report.update(verified_example=case, maximum_score_difference=max(errors),
                  maximum_position_difference_nm=max(positions),
                  maximum_rate_difference_nm_per_s=max(rates),
                  archived_clock_match=True)


def _clock_table(rows):
    print("\nNext complete row after a modeled 2 s response")
    print("Look    Row    Addresses left    Wall time left    Trace dwell left")
    for v in rows:
        print(f"{v['visit']:>4} {v['next_row_after_2s']:>6} "
              f"{v['addresses_from_next_row']:>15,d}"
              f"{v['seconds_from_next_row_to_last_sample']:>15.3f} s"
              f"{v['trace_from_next_row_s']:>16.3f} s")
    if rows[-1]["visit"] == 2:
        v = rows[-1]
        print(f"Last look clears the 20 s elapsed-time minimum by "
              f"{1000*v['wall_margin_above_20s_s']:.1f} ms.")
        print(f"An extra delay over {v['additional_delay_before_losing_row_s']:.4f} s "
              f"misses row {v['next_row_after_2s']} and leaves at most "
              f"{v['wall_if_one_row_later_s']:.3f} s.")


def show(report):
    print(f"Study 14B   •   cap2/fusion   •   {report['calibration']}")
    if report.get("status") == "REFUSED":
        print(f"REFUSED   {report['reason']}")
        if report["first_alert_s"] is not None:
            print(f"Earlier warning retained at {report['first_alert_s']:.1f} s.")
        print(report["recommendation"])
        print(report["restart_risk"])
        return
    print(f"Heater {report['program']}   •   announced switch at {report['announcement_s']} s")
    if "visits" in report:
        print("Visit      Samples    First sample    Last sample    Release    Issue")
        for v in report["visits"]:
            name = "Warm" if not v["visit"] else f"Look {v['visit']}"
            issue = f"{v['issue_s']:.1f} s" if v["visit"] else "—"
            print(f"{name:<10}{v['sample_count']:>8}{v['first_sample_s']:>14.6f} s"
                  f"{v['last_sample_s']:>13.6f} s{v['release_s']:>9} s{issue:>9}")
        print("Each in-scan visit extends 200 central intervals by 10 ms each.")
        print("19,267 addresses in 272 s, including 134.4 s of specimen tracing.")
        _clock_table(report["visits"][1:])
        if "template" in report:
            print(f"Blank CSV forms for {report['template_looks']} look(s) in {report['template']}")
    else:
        print(f"\n{report['status']}   {report['recommendation']}")
        print(f"Rule   {report['evidence_kind']} > {report['threshold']!r}")
        print("Look    Issue      Score    Score margin    Apparent rate    Result")
        for v in report["looks"]:
            result = "crossed" if v["crossed"] else "below or equal"
            print(f"{v['visit']:>4} {v['issue_s']:>7.1f} s {v['evidence']:>9.5f}"
                  f"{v['margin']:>15.5f} {v['signed_rate_nm_per_s']:>12.5f} nm/s    {result}")
        if report["first_alert_s"] is not None:
            print(f"First modeled warning at {report['first_alert_s']:.1f} s.")
        _clock_table(report["looks"])
        print(report["timing"])
        if "verified_example" in report:
            print(f"Verified {report['verified_example']} against recorded clock, positions and rates."
                  f" Maximum score difference {report['maximum_score_difference']:.3g}.")
        if "csv_export" in report:
            print(f"Inputs written to {report['csv_export']}")
    print("\n" + report["restart_risk"])
    print(report["applicability"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="local 14B NPZ file or filled CSV directory")
    parser.add_argument("--demo", nargs="?", const="H", choices=("G", "H", "I"),
                        help="replay and verify an archived simulated example, default H")
    parser.add_argument("--template", type=Path, help="create a new directory for blank CSV inputs")
    parser.add_argument("--schedule", action="store_true", help="show the 14B clock and remaining times")
    parser.add_argument("--program", choices=PROGRAMS, help="publicly planned heater program")
    parser.add_argument("--announcement", type=int, choices=ANNOUNCEMENTS, help="announced switch in seconds")
    parser.add_argument("--looks", type=int, choices=(1, 2), help="demo or template prefix length")
    parser.add_argument("--export-csv", type=Path, help="save validated observations in a new directory")
    parser.add_argument("--json", action="store_true", help="print the full machine-readable report")
    args = parser.parse_args(argv)
    if sum(bool(v) for v in (args.input, args.demo, args.schedule, args.template)) != 1:
        parser.error("Choose one input, --demo, --template or --schedule")
    planning = args.schedule or args.template is not None
    if planning and not (args.program and args.announcement):
        parser.error("Provide --program and --announcement for the planned clock")
    if not planning and (args.program or args.announcement):
        parser.error("The supplied measurements already specify their heating clock")
    if args.looks and not (args.template or args.demo):
        parser.error("Use --looks only with --demo or --template")
    if args.export_csv and planning:
        parser.error("Use --export-csv only with measurements")
    try:
        dest = args.template or args.export_csv
        if dest and (dest.exists() or dest.is_symlink()):
            raise Refusal("Choose a new output directory. Existing files are preserved.")
        if planning:
            report = study14.schedule(args.program, args.announcement)
            if args.template:
                grid = study14.packet_grid(args.program, args.announcement, args.looks or 2)
                write_csv(args.template, grid)
                report.update(template=str(args.template), template_looks=args.looks or 2)
        else:
            path = EXAMPLES / (args.demo+".npz") if args.demo else args.input
            packet = study14.load(path)
            if args.looks:
                packet = study14.prefix(packet, args.looks)
            report = study14.advise(packet)
            if args.demo and report["status"] != "REFUSED":
                _verify(args.demo, report)
            if args.export_csv and report["status"] != "REFUSED":
                write_csv(args.export_csv, packet)
                report["csv_export"] = str(args.export_csv)
    except (Refusal, OSError) as error:
        report = refusal(error)
        report.update(profile="14B", applicability=study14.LIMIT, restart_risk=study14.RESTART)
    if args.json:
        print(json.dumps(report, allow_nan=False, indent=2))
    else:
        show(report)
    return 2 if report.get("status") == "REFUSED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
