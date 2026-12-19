"""Offline check of a simulated AFM marker protocol. No scanner connection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    # Keep the CLI local, single-threaded and usable from a read-only checkout.
    import os
    for lib in ("OPENBLAS", "OMP", "MKL", "BLIS", "NUMEXPR"):
        os.environ[lib + "_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    sys.dont_write_bytecode = True

from markercheck import Refusal, advise, clock, load, packet_grid, prefix, write_csv
from markercheck.engine import refusal
from markercheck.protocol import ANNOUNCEMENTS, PROGRAMS, RULES, checked, require


EXAMPLES = Path(__file__).resolve().parent / "examples"
CHECKS_SHA = "94a3b3a14e9e568885fc4157708680413dff68fa6653959d253314d9ac98e047"


def verify_example(case, report):
    """Recorded answers never enter the predictor. Read them only after replay."""
    book = json.loads(checked(EXAMPLES / "checks.json", CHECKS_SHA))
    entry = book[case]
    checked(EXAMPLES / (case + ".npz"), entry["sha256"])
    errors = [abs(row["evidence"]-entry["scores"][j]) for j, row in enumerate(report["looks"])]
    require(errors and max(errors) <= 1.e-8, "Replay failed the archived evidence comparison")
    report["verified_example"] = case
    report["maximum_score_difference"] = max(errors)


def show_schedule(report):
    print(f"{report['profile']}  |  {report['policy']}  |  {report['calibration']}")
    print(f"Heater {report['program']}   •   announced switch at {report['announcement_s']} s")
    print("Visit     Samples     First sample     Last sample   Release   Advisory")
    for v in report["visits"]:
        name = "Warm" if not v["visit"] else f"Look {v['visit']}"
        issue = f"{v['issue_s']:.1f} s" if v["visit"] else "—"
        print(f"{name:<10}{v['sample_count']:>6}{v['first_sample_s']:>15.6f} s"
              f"{v['last_sample_s']:>14.6f} s{v['release_s']:>7d} s{issue:>11}")
    if "template" in report:
        print(f"Blank input forms written to {report['template']}")


def show_report(report):
    print(f"{report['status']}  |  {report['calibration']}")
    if report["status"] == "REFUSED":
        print(report["reason"])
        if report["first_alert_s"] is not None:
            print(f"An earlier warning remains in force at {report['first_alert_s']:.1f} s.")
        print(report["recommendation"])
        return
    print(f"{report['profile']}  •  {report['policy']}  •  {report['program']} program"
          f"  •  announced switch {report['announcement_s']} s")
    print(f"Rule   {report['evidence_kind']} > {report['threshold']!r}")
    print("Look     Issue      Evidence    Marker rate    Specimen samples left    Result")
    for item in report["looks"]:
        result = "crossed" if item["crossed"] else "below or equal"
        print(f"{item['visit']:>3d} {item['issue_s']:>9.1f} s {item['evidence']:>11.6f}"
              f" {item['signed_rate_nm_per_s']:>9.4f} nm/s"
              f"{item['specimen_addresses_remaining']:>17,d}          {result}")
    if report["first_alert_s"] is not None:
        print(f"First modeled warning at {report['first_alert_s']:.1f} s.")
    print(report["recommendation"])
    print(report["timing"])
    if "verified_example" in report:
        print(f"Verified recorded example {report['verified_example']}."
              f" Maximum score difference {report['maximum_score_difference']:.3g}.")
    if "csv_export" in report:
        print(f"Inputs written to {report['csv_export']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, help="NPZ file or filled CSV directory")
    parser.add_argument("--demo", nargs="?", const="C", choices=("A", "B", "C"),
                        help="verify one previously recorded synthetic example")
    parser.add_argument("--template", type=Path, help="write a new CSV input directory")
    parser.add_argument("--schedule", action="store_true", help="show the public visit schedule")
    parser.add_argument("--profile", choices=tuple(RULES), help="template or schedule protocol")
    parser.add_argument("--program", choices=PROGRAMS, help="planned heater program")
    parser.add_argument("--announcement", type=int, choices=ANNOUNCEMENTS,
                        help="announced heater switch in seconds")
    parser.add_argument("--looks", type=int, choices=(1, 2), help="demo or template prefix length")
    parser.add_argument("--export-csv", type=Path, help="write the loaded observations to a new directory")
    parser.add_argument("--json", action="store_true", help="print a machine-readable report")
    args = parser.parse_args(argv)
    if sum(bool(v) for v in (args.input, args.demo, args.template, args.schedule)) != 1:
        parser.error("Choose an input, --demo, --template or --schedule")
    plan_mode = bool(args.template or args.schedule)
    if plan_mode and (not args.program or not args.announcement):
        parser.error("Choose the public --program and --announcement for this clock")
    if not plan_mode and (args.program or args.announcement or args.profile):
        parser.error("The input already carries its public protocol metadata")
    if args.looks and not (args.template or args.demo):
        parser.error("Use --looks only with --demo or --template")
    if args.export_csv and plan_mode:
        parser.error("Use --export-csv only with an observation packet")
    try:
        out = args.template or args.export_csv
        if out is not None and (out.exists() or out.is_symlink()):
            raise Refusal("An output folder must be new. Existing inputs are never overwritten.")
        if plan_mode:
            spec = args.profile or "12B", args.program, args.announcement
            report = clock(*spec).summary()
            if args.template:
                write_csv(args.template, packet_grid(*spec, looks=args.looks or 2))
                report["template"] = str(args.template)
                report["template_looks"] = args.looks or 2
        else:
            source = EXAMPLES / (args.demo + ".npz") if args.demo else args.input
            data = load(source)
            if args.looks:
                data = prefix(data, args.looks)
            report = advise(data)
            if args.demo and report["status"] != "REFUSED":
                verify_example(args.demo, report)
            if args.export_csv and report["status"] != "REFUSED":
                write_csv(args.export_csv, data)
                report["csv_export"] = str(args.export_csv)
    except (Refusal, OSError) as exc:
        report = refusal(exc)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    elif plan_mode and report.get("status") != "REFUSED":
        show_schedule(report)
    else:
        show_report(report)
    return 2 if report.get("status") == "REFUSED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
