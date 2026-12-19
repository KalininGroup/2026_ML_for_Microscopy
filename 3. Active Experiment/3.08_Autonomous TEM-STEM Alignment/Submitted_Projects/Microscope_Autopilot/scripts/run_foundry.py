"""Run the skill foundry on one board (WP04 / WP05 / WP07).

Usage:
  .venv\\Scripts\\python.exe scripts\\run_foundry.py --board tem-focus-stig --seeds 1-10
Prints the run id, best candidate path, leaderboard rows and ledger totals.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autopilot import config  # noqa: E402
from autopilot.foundry.tournament import Tournament  # noqa: E402
from autopilot.ledger import Ledger, read, summarize  # noqa: E402
from autopilot.router import Router  # noqa: E402


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", required=True)
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--strategies", type=int, default=3)
    ap.add_argument("--candidates", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--out-root", default="runs/foundry")
    ap.add_argument("--ledger", default=None)
    args = ap.parse_args()

    config.api_key()  # fail early if missing
    stamp = time.strftime("%Y%m%d-%H%M%S")
    ledger_path = Path(args.ledger or Path(args.out_root) / f"ledger-{args.board}-{stamp}.jsonl")
    ledger = Ledger(ledger_path)
    router = Router(ledger, run_id=f"foundry-{args.board}")

    t = Tournament(
        router, args.board, parse_seeds(args.seeds),
        out_root=args.out_root, n_strategies=args.strategies,
        n_candidates=args.candidates, rounds=args.rounds,
    )
    data = t.run()
    print(json.dumps({
        "run_id": data["run_id"],
        "out_dir": str(t.out_dir),
        "leaderboard_json": str(t.out_dir / "leaderboard.json"),
        "ledger": str(ledger_path),
        "best": data["best"],
        "ledger_summary": summarize(read(ledger_path)),
    }, indent=1))
    for row in data["leaderboard"]:
        print(f"{row['id']:14s} {row['strategy']:20s} r{row['round']} {row['status']:8s} "
              f"mean={row['mean_score']} acq={row['mean_acquisitions']} err={(row['error'] or '')[:60]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
