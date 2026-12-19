"""Command line: run, capabilities, delivery, ask and replay."""

import argparse
import sys
from pathlib import Path

from find_it_measure_it import capabilities, report
from find_it_measure_it.pipeline import STAGES, run
from find_it_measure_it.request_parser import parse_request
from find_it_measure_it.replay import NO_REPLAY_REASON, no_replay_stage

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ("brass", "polymer", "wire")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="find_it_measure_it", description="Correlative evidence engine.")
    sub = p.add_subparsers(dest="command", required=True)
    folder_args = argparse.ArgumentParser(add_help=False)
    folder_args.add_argument(
        "--data", type=Path, default=ROOT / "Datasets", help="data folder (default: Datasets/ at project root)"
    )
    folder_args.add_argument(
        "--output", type=Path, default=ROOT / "outputs", help="output folder (default: outputs/ at project root)"
    )
    r = sub.add_parser("run", parents=[folder_args], help="full workflow and report for a sample")
    r.add_argument("sample", choices=SAMPLES)
    c = sub.add_parser("capabilities", help="the capabilities matrix from the three samples' reports")
    c.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs",
        help="output folder (default: outputs/ at project root)",
    )
    en = sub.add_parser("deliver", help="the set's documents, from the three samples' reports")
    en.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs",
        help="output folder (default: outputs/ at project root)",
    )
    pe = sub.add_parser(
        "ask",
        parents=[folder_args],
        help="full workflow and report for a sample, with the plan answering the typed request",
    )
    pe.add_argument("sample", choices=SAMPLES)
    pe.add_argument("request")
    rp = sub.add_parser(
        "replay",
        parents=[folder_args],
        help="the efficiency proof: full workflow and report for a sample, plus the replay claims",
    )
    rp.add_argument("sample", choices=SAMPLES)
    a = p.parse_args(argv)
    if a.command in ("capabilities", "deliver"):
        missing = [x for x in SAMPLES if not (a.output / x / "report.json").is_file()]
        if missing:
            print(f"{a.command}: missing report for {', '.join(missing)}; run `run <sample>` first", file=sys.stderr)
            return 2
        if a.command == "deliver":
            docs = report.deliver(a.output)
            print(f"delivery written to {a.output}: {', '.join(d['file'] for d in docs)}")
            return 0
        capabilities.save(a.output)
        print(f"capabilities written to {a.output / 'capabilities.md'}")
        return 0
    if a.command == "replay" and no_replay_stage in STAGES[a.sample]:  # before the workflow: the sample has no replay
        print(f"replay: {NO_REPLAY_REASON}", file=sys.stderr)
        return 2
    request = a.request if a.command == "ask" else None
    if request is not None:
        try:  # before the workflow: a request outside the vocabulary does not spend the sample's minutes
            parse_request(request)
        except ValueError as e:
            print(f"ask: {e}", file=sys.stderr)
            return 2
    ctx = run(a.sample, a.data, a.output, request)
    if request is not None:
        pl = ctx.results["plan"]
        print(f"request: {pl['interpretation']}; plan of {len(pl['plan'])} steps")
    if a.command == "replay":
        for ev in ctx.results["replay"]["ledger"]:
            print(f"replay: {ev.conclusion}: {ev.value}, {ev.state}")
    print(
        f"{a.sample}: {len(ctx.scene.channels)} channels, {len(ctx.scene.findings)} findings; "
        f"report at {a.output / a.sample / 'report.html'}"
    )
    return 0
