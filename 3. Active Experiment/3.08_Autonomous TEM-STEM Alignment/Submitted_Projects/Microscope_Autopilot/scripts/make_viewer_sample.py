"""Build viewer/sample.jsonl for the replay viewer (WP08).

Combines two REAL ledgers so every viewer feature has data:
  - the WP04 TEM tournament ledger (real model calls: planner/writer/fixer rows)
  - a mock demo flight with a tight acquisition budget (blocked budget row),
    plus one deliberately out-of-range set the gate refuses (blocked set row)

    .venv\\Scripts\\python.exe scripts\\make_viewer_sample.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from autopilot import ledger as ledger_mod  # noqa: E402
from autopilot.flight import Blocked, FlightController  # noqa: E402
from autopilot.instruments.mock import MockScope  # noqa: E402
from autopilot.safety import Limit, SafetyGate  # noqa: E402
from autopilot.skills.focus import coordinate_search  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
MOCK_LIMITS = {
    "defocus_nm": Limit(-200, 200),
    "stig_x": Limit(-100, 100),
    "stig_y": Limit(-100, 100),
}


def main() -> int:
    scope = MockScope(seed=1)
    tmp = REPO / "runs" / "viewer-sample-flight.jsonl"
    if tmp.exists():
        tmp.unlink()
    gate = SafetyGate(MOCK_LIMITS, max_acquisitions=20)   # tight: the budget blocks mid-flight
    flight = FlightController(scope, gate, ledger_mod.Ledger(tmp), board="mock", seed=1, run_id="sample-flight")
    flight.fly(
        coordinate_search,
        score=scope.true_error,
        spans={"defocus_nm": 80.0, "stig_x": 40.0, "stig_y": 40.0},
    )
    try:  # a set the gate must refuse (out of range) — logged as a blocked command
        flight.set(defocus_nm=9999.0)
    except Blocked:
        pass

    rows = []
    for src in ("runs/foundry/ledger-wp04-tem.jsonl", "runs/viewer-sample-flight.jsonl"):
        p = REPO / src
        if p.exists():
            rows += ledger_mod.read(p)
        else:
            print(f"warning: {p} missing; skipped", file=sys.stderr)
    out = REPO / "viewer" / "sample.jsonl"
    out.parent.mkdir(exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, default=str) + "\n")
    print(f"wrote {len(rows)} rows to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
