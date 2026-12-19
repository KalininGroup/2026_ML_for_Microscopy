"""Simulation replay and independent diagnostics for measured intensities."""
import argparse
import csv
import io
import json
import os
from pathlib import Path
import sys
import unittest

import numpy as np

from . import fixtures, inputs, scalar
from .integrity import verify_models
from .motion.diagnostic import diagnose, known_target
from .reference.check import check_files
from .score import score


ROOT = Path(__file__).resolve().parents[1]
DEMO = ("starter", "pooled16", "weighted16", "wait", "compact", "rescue_bright", "projection48")


def parser():
    base = argparse.ArgumentParser(
        description="Compare simulated holography policies, or inspect measured references offline.",
        allow_abbrev=False,
    )
    sub = base.add_subparsers(dest="command")

    def new(name, help_text):
        return sub.add_parser(name, help=help_text, description=help_text, allow_abbrev=False)

    demo = new("demo", "Run deterministic software illustrations without scientific sampling.")
    demo.add_argument("--json", action="store_true")
    new("test", "Check numerical regressions, input handling and refusal behavior.")
    new("examples", "Write six toy stacks, phase targets and an example index.").add_argument("directory", type=Path)
    new("methods", "List all scalar method names.")
    new("notebook", "Execute Replay.ipynb in a fresh local notebook environment.").add_argument(
        "--output", type=Path, required=True, help="New .ipynb file.")
    for name, help_text in (
        ("trace", "Show a single simulated policy up to its own stopping time."),
        ("compare", "Compare simulated policies at their respective stops."),
        ("score", "Grade a CSV index of compatible simulations with known targets."),
        ("motion", "Save full-stack phase diagnostics for a confirmed simulation. No tiles qualify."),
    ):
        p = new(name, help_text)
        p.add_argument("path", type=Path, help="index.csv" if name == "score" else "16-pair counts.npy")
        p.add_argument("--simulation", action="store_true", required=True,
                       help="Confirm a simulation on the documented grid. Never use on a recording.")
        if name == "trace":
            p.add_argument("--method", default="wait", choices=scalar.METHODS)
        if name in ("compare", "score"):
            p.add_argument("--methods", nargs="+", choices=scalar.METHODS, default=scalar.METHODS)
        if name in ("compare", "motion"):
            p.add_argument("--truth", type=Path, help="Optional separate initial phase array for grading only.")
        if name == "motion":
            p.add_argument("--ramp-bound-mrad", required=True, type=float,
                           help="Externally supported horizontal coefficient, 0 to 10 mrad.")
            p.add_argument("--output", type=Path, required=True, help="New .npz file.")
    p = new("reference", "Inspect measured intensity arrays with one common signed carrier. Always withhold.")
    p.add_argument("object", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("--carrier", type=int, nargs=2, required=True, metavar=("ROW", "COLUMN"))
    p.add_argument("--radius", type=int, required=True)
    p.add_argument("--search", type=int, default=3)
    p.add_argument("--shape", type=int, nargs=2, metavar=("ROWS", "COLUMNS"))
    p.add_argument("--shifts", type=Path, help="Optional verified object correction shifts in output pixels.")
    p = new("public", "Check the pinned Luo vacuum data prepared by the organizers. No download.")
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    return base


def demonstration():
    records = {}
    for case in ("default", "bright", "steady", "recovery", "faint"):
        counts, truth = fixtures.example(case)
        estimates = scalar.compare(counts, DEMO)
        records[case] = [scalar.evaluate(x, truth) for x in estimates.values()]
    return dict(illustration="Integer fringes without shot noise. These are software examples only.",
                notation="R is a simulated report. W is a refusal. Numbers count both frame types.",
                examples=records)


def render_demo(data):
    print(data["illustration"])
    print(data["notation"])
    print("Case".ljust(12) + "".join(name.rjust(max(11, len(name)+2)) for name in DEMO))
    for key, cases in data["examples"].items():
        row = key.ljust(12)
        for test in cases:
            text = ("R" if test["decision"] == "report" else "W") + str(test["total_frames"])
            row += text.rjust(max(11, len(test["method"])+2))
        print(row)
    print("A scalar decision authorizes no spatial map. See Replay.ipynb for the evidence.")


def motion_result(args):
    if args.output.suffix != ".npz" or args.output.exists() or args.output.is_symlink():
        raise ValueError("Specify a new .npz file.")
    maps, note = diagnose(inputs.counts(args.path), confirmed=args.simulation, ramp_bound_mrad=args.ramp_bound_mrad)
    if args.truth:
        grades = known_target(maps, inputs.target(args.truth))
        maps.update({key+"_truth_error": value for key, value in grades.items()})
        note["truth_grading"] = "Worst normalized error per tile, using the study's 10 mrad reserve."
    buffer = io.BytesIO()
    np.savez(buffer, **maps, summary=json.dumps(note, allow_nan=False))
    with args.output.open("xb") as f:
        f.write(buffer.getbuffer())
    return note


def execute(args):
    if args.command in (None, "demo"):
        data = demonstration()
        if getattr(args, "json", False):
            return data
        render_demo(data)
        return None
    if args.command == "examples":
        return fixtures.save_examples(args.directory)
    if args.command == "methods":
        return dict(methods=scalar.METHODS)
    if args.command == "notebook":
        from .notebook import rerun
        return rerun(args.output)
    if args.command == "trace":
        return scalar.replay(inputs.counts(args.path), args.method).record()
    if args.command == "compare":
        result = scalar.compare(inputs.counts(args.path), args.methods)
        if args.truth:
            truth = inputs.target(args.truth)
            return {k: scalar.evaluate(v, truth) for k, v in result.items()}
        return {k: v.record() for k, v in result.items()}
    if args.command == "score":
        return score(args.path, args.methods)
    if args.command == "motion":
        return motion_result(args)
    if args.command == "reference":
        return check_files(args.object, args.reference, carrier=args.carrier, radius=args.radius,
                           shape=args.shape, search=args.search, shifts=args.shifts)
    if args.command == "public":
        from .reference import luo
        luo.manifest(args.data.resolve(strict=True))
        args.output.mkdir(exist_ok=False)
        luo.run(args.data, args.output, lambda: None)
        return dict(decision="withhold", pairs=38, recorded_frames=76, new_exposures=0)
    raise ValueError("Unsupported command.")


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        verify_models()
        if args.command == "test":
            suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
            if suite.countTestCases() == 0:
                raise ValueError("Test suite is missing.")
            return 0 if unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful() else 1
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            value = execute(args)
        if value is not None:
            print(json.dumps(value, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, AssertionError, ArithmeticError, KeyError, RuntimeError,
            EOFError, UnicodeError, csv.Error, np.linalg.LinAlgError) as error:
        print(json.dumps(dict(decision="withhold", reason=str(error) or type(error).__name__)),
              file=sys.stderr)
        return 2
