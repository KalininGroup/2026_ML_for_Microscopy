"""Run the WP07 routed-vs-pinned comparison (live API).

Usage:
  .venv\\Scripts\\python.exe scripts\\run_compare.py --board tem-focus-stig --seeds 1-10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autopilot import config  # noqa: E402
from autopilot.evals.compare import PINNED_LARGE, PINNED_SMALL, compare, render  # noqa: E402


def parse_seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        out += list(range(int(a), int(b) + 1)) if b else [int(a)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--board", default="tem-focus-stig")
    ap.add_argument("--seeds", default="1-10")
    ap.add_argument("--strategies", type=int, default=2)
    ap.add_argument("--candidates", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--out-root", default="runs/evals")
    ap.add_argument("--conditions", default="auto,pinned-small,pinned-large")
    a = ap.parse_args()
    config.api_key()
    all_conditions = {"auto": None, "pinned-small": PINNED_SMALL, "pinned-large": PINNED_LARGE}
    wanted = {c.strip(): all_conditions[c.strip()] for c in a.conditions.split(",")}
    rows = compare(
        a.board, parse_seeds(a.seeds), out_root=a.out_root,
        n_strategies=a.strategies, n_candidates=a.candidates, rounds=a.rounds,
        conditions=wanted,
    )
    table = render(rows)
    print(table)
    Path(a.out_root).mkdir(parents=True, exist_ok=True)
    Path(a.out_root, "compare-table.md").write_text(table + "\n", encoding="utf-8")
    Path(a.out_root, "compare-rows.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
