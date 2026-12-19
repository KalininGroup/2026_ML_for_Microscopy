"""Command line: `python -m autopilot demo` and `python -m autopilot ledger <file>`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import ledger as ledger_mod
from .flight import FlightController
from .instruments.mock import MockScope
from .safety import Limit, SafetyGate
from .skills.focus import coordinate_search

MOCK_LIMITS = {
    "defocus_nm": Limit(-200, 200),
    "stig_x": Limit(-100, 100),
    "stig_y": Limit(-100, 100),
}


def demo(seed: int, out: Path) -> dict:
    scope = MockScope(seed=seed)
    ledger = ledger_mod.Ledger(out)
    gate = SafetyGate(MOCK_LIMITS, max_acquisitions=60)
    flight = FlightController(scope, gate, ledger, board="mock", seed=seed)
    result = flight.fly(
        coordinate_search,
        score=scope.true_error,
        spans={"defocus_nm": 80.0, "stig_x": 40.0, "stig_y": 40.0},
    )
    result["ledger"] = str(out)
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="autopilot")
    sub = parser.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="fly the baseline focus skill on the mock microscope")
    d.add_argument("--seed", type=int, default=1)
    d.add_argument("--out", type=Path, default=None)
    s = sub.add_parser("ledger", help="summarise a ledger file")
    s.add_argument("path", type=Path)
    args = parser.parse_args(argv)

    if args.cmd == "demo":
        out = args.out or Path("runs") / f"mock-seed{args.seed}.jsonl"
        if out.exists():
            out.unlink()
        print(json.dumps(demo(args.seed, out), indent=2))
    else:
        print(json.dumps(ledger_mod.summarize(ledger_mod.read(args.path)), indent=2))


if __name__ == "__main__":
    main()
