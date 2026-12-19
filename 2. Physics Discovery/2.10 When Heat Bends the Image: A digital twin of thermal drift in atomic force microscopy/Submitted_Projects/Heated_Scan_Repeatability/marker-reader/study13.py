"""Study 13B offline marker check. Simulated calibration only."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __name__ == "__main__":
    import os
    for lib in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR"):
        os.environ[lib + "_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    sys.dont_write_bytecode = True

from markercheck import Refusal, study13, write_csv
from markercheck.engine import refusal
from markercheck.protocol import ANNOUNCEMENTS, PROGRAMS, checked, require
from reader import show_report, show_schedule


EXAMPLES = Path(__file__).resolve().parent / "examples"
CHECKS_SHA = "f5f44207f8f465d87d4cf5366f766c10a9a4ad40a3c1c0e35a5958d469e1d99c"


def _verify(case, report):
    """Open the recorded answers only after completing the requested prefix."""
    checks = json.loads(checked(EXAMPLES / "checks13.json", CHECKS_SHA))[case]
    checked(EXAMPLES / (case+".npz"), checks["sha256"])
    differences = [abs(row["evidence"]-checks["scores"][i])
                   for i, row in enumerate(report["looks"])]
    require(differences and max(differences) <= 1.e-8, "Recorded 13B evidence check failed")
    report.update(verified_example=case, maximum_score_difference=max(differences))


def _print(report):
    if report.get("status") == "REFUSED":
        show_report(report)
        return
    if "visits" in report:
        show_schedule(report)
        views = report["visits"][1:]
    else:
        show_report(report)
        views = report["looks"]
    print("\nModeled opportunity after a 2 s response, at the next complete row")
    print("Look    Row (0-based)    Wall time left    Trace dwell left    Addresses")
    for row in views:
        index = row["next_row_after_2s"]
        if index is None:
            print(f"{row['visit']:>4d}    No complete row remains")
            continue
        print(f"{row['visit']:>4d}    {index:>13d}    "
              f"{row['seconds_from_next_row_to_last_sample']:>11.3f} s    "
              f"{row['trace_dwell_from_next_row_s']:>13.3f} s  "
              f"{row['remaining_specimen_addresses_from_next_row']:>10,d}")
    print("\n" + report["applicability"])
    print(report["interpretation"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="local 13B NPZ or CSV directory")
    parser.add_argument("--demo", nargs="?", const="E", choices=("D", "E", "F"),
                        help="replay a retained 13B example, default E")
    parser.add_argument("--template", type=Path, help="new directory for blank CSV input forms")
    parser.add_argument("--schedule", action="store_true", help="display the public 13B clock")
    parser.add_argument("--announcement", type=int, choices=ANNOUNCEMENTS,
                        help="planned heater switch time in seconds")
    parser.add_argument("--program", choices=PROGRAMS, help="public heater program")
    parser.add_argument("--looks", type=int, choices=(1, 2), help="prefix for demo or template")
    parser.add_argument("--export-csv", type=Path, help="copy validated observations to a new directory")
    parser.add_argument("--json", action="store_true", help="print JSON")
    args = parser.parse_args(argv)
    if sum(bool(v) for v in (args.input, args.demo, args.schedule, args.template)) != 1:
        parser.error("Choose an input, --demo, --schedule or --template")
    planning = args.schedule or args.template is not None
    if planning and not (args.program and args.announcement):
        parser.error("Supply --program and --announcement for the planned clock")
    if not planning and (args.program or args.announcement):
        parser.error("The measurement packet already specifies its heating clock")
    if args.looks and not (args.template or args.demo):
        parser.error("Use --looks only with --demo or --template")
    if args.export_csv and planning:
        parser.error("Use --export-csv with a measurement packet")
    try:
        dest = args.template or args.export_csv
        if dest and (dest.exists() or dest.is_symlink()):
            raise Refusal("Choose an unused directory. Existing results are preserved.")
        if planning:
            report = study13.schedule(args.program, args.announcement)
            if args.template:
                grid = study13.packet_grid(args.program, args.announcement, args.looks or 2)
                write_csv(args.template, grid)
                report.update(template=str(args.template), template_looks=args.looks or 2)
        else:
            path = EXAMPLES / (args.demo+".npz") if args.demo else args.input
            packet = study13.load(path)
            if args.looks:
                packet = study13.prefix(packet, args.looks)
            report = study13.advise(packet)
            if args.demo and report["status"] != "REFUSED":
                _verify(args.demo, report)
            if args.export_csv and report["status"] != "REFUSED":
                write_csv(args.export_csv, packet)
                report["csv_export"] = str(args.export_csv)
    except (Refusal, OSError) as error:
        report = refusal(error)
        report.update(profile="13B", applicability=study13.RATE_LIMIT)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        _print(report)
    return 2 if report.get("status") == "REFUSED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
