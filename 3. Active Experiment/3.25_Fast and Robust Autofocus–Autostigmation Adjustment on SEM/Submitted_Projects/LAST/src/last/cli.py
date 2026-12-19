"""LAST's offline, input preparation and replay commands."""

import argparse
import json
import sys
from pathlib import Path

from .evidence import BASELINE, compare_traces, verify
from .protocol import CLASSICAL_ARMS, LEARNED_ARMS, load_protocol
from .reporting import check_summary, summarize
from .setup import prepare_data, prepare_source


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(
        prog="last", description="Learned Autofocus and Stigmation Tuning"
    )
    commands = root.add_subparsers(dest="command", required=True)
    check = commands.add_parser(
        "verify", help="Verify paired coverage and complete vol_20 reference traces"
    )
    check.add_argument("--evidence", type=Path, default=BASELINE)
    stats = commands.add_parser(
        "stats", help="Regenerate exact-stop, visit, scan and paired summaries"
    )
    stats.add_argument("--evidence", type=Path, default=BASELINE)
    stats.add_argument(
        "--check", action="store_true", help="Require equality with the shipped summary"
    )
    stats.add_argument("--output", type=Path, help="Write a new JSON file")
    source = commands.add_parser(
        "prepare-source", help="Verify and extract the pinned simulator ZIP"
    )
    source.add_argument("zip", type=Path)
    source.add_argument("destination", type=Path)
    source.add_argument(
        "--allow-repacked",
        action="store_true",
        help="Accept another ZIP only when every file matches the pinned source",
    )
    data = commands.add_parser(
        "prepare-data", help="Verify the official data ZIP and extract specified grids"
    )
    data.add_argument("zip", type=Path)
    data.add_argument("destination", type=Path)
    data.add_argument(
        "--volumes", nargs="+", required=True, help="Volume IDs, or all for this split"
    )
    data.add_argument(
        "--development",
        action="store_true",
        help="Select the 32 official training volumes",
    )
    run = commands.add_parser(
        "replay", help="Run the pinned simulator and compare canonical episodes"
    )
    run.add_argument("dataset", type=Path)
    run.add_argument("output", type=Path, help="New .jsonl.gz path")
    selectors(run)
    run.add_argument("--workers", type=int, default=1)
    compare = commands.add_parser(
        "compare",
        help="Compare an existing raw replay with frozen episode fingerprints",
    )
    compare.add_argument("traces", type=Path)
    selectors(compare)
    return root


def selectors(command: argparse.ArgumentParser) -> None:
    command.add_argument(
        "--volumes", nargs="+", default=["vol_20"], help="Volume IDs, or all"
    )
    command.add_argument(
        "--arms",
        nargs="+",
        choices=CLASSICAL_ARMS + LEARNED_ARMS,
        default=[*LEARNED_ARMS, "history", "verified"],
    )
    command.add_argument(
        "--stride",
        type=int,
        default=1,
        help="Keep every nth frozen start for a smoke replay",
    )


def main(argv: list[str] | None = None) -> int:
    command = parser()
    args = command.parse_args(argv)
    try:
        if args.command == "verify":
            records, traces = verify(args.evidence)
            print(
                f"Verified {records:,} paired records and {traces:,} ordered vol_20 reference traces."
            )
        elif args.command == "stats":
            result = summarize(args.evidence)
            if args.check:
                check_summary(result)
                print(
                    "Recomputed statistics match the shipped summary.", file=sys.stderr
                )
            text = json.dumps(result, indent=2) + "\n"
            if args.output:
                with args.output.open("x", encoding="utf-8", newline="\n") as target:
                    target.write(text)
            else:
                print(text, end="")
        elif args.command == "prepare-source":
            prepare_source(
                args.zip, args.destination, allow_repacked=args.allow_repacked
            )
            print(f"Verified simulator source: {args.destination}")
        elif args.command == "prepare-data":
            split = "development_volumes" if args.development else "evaluation_volumes"
            volumes = (
                load_protocol()[split] if args.volumes == ["all"] else args.volumes
            )
            prepare_data(args.zip, args.destination, volumes, args.development)
            print(f"Extracted {len(volumes)} verified volumes: {args.destination}")
        else:
            volumes = (
                load_protocol()["evaluation_volumes"]
                if args.volumes == ["all"]
                else args.volumes
            )
            arms = tuple(args.arms)
            if args.stride < 1:
                raise ValueError("Stride must be positive")
            if args.command == "replay":
                from .replay import replay

                if not args.output.name.endswith(".jsonl.gz"):
                    raise ValueError("Replay output must end in .jsonl.gz")
                count = replay(
                    args.dataset.resolve(),
                    args.output.resolve(),
                    volumes,
                    arms,
                    args.stride,
                    args.workers,
                )
                print(f"Simulator rerun matched {count:,} ordered episode records.")
            else:
                count = compare_traces(args.traces, volumes, arms, args.stride)
                print(f"Matched {count:,} saved episode records.")
    except (
        EOFError,
        ImportError,
        KeyError,
        OSError,
        RuntimeError,
        ValueError,
    ) as error:
        print(f"LAST: {error}", file=sys.stderr)
        return 1
    return 0
