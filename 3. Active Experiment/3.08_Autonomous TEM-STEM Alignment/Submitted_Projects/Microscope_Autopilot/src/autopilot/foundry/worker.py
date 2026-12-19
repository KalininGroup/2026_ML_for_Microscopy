"""Sandbox worker: scores ONE candidate file on ONE board, writes JSON, exits.

Run by runner.py as a subprocess (never imported by the main process):
    python worker.py --candidate path.py --board <board> --seeds 1,2,3 --out result.json

Boards:
  mock            offline MockScope behind a restricted shim (no simulator needed)
  tem-focus-stig / corrector-ronch   the real twin, via the kit's own evaluate.py episode runner
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[3]
MOCK_BUDGET = 60


class MockTem:
    """The mock scope behind the same restricted surface a challenge submission sees."""

    def __init__(self, scope, budget: int = MOCK_BUDGET):
        self._scope = scope
        self._budget = budget
        self.used = 0

    def set(self, **knobs):
        self._scope.set(**knobs)

    def acquire(self, steps=None):
        if self.used >= self._budget:
            raise RuntimeError("acquisition budget used up")
        self.used += 1
        img = self._scope.acquire()
        return SimpleNamespace(image=img, arrays={"image": img}, meta={"calibration": {}})

    def state(self):
        return self._scope.state()

    def aberrations(self, **values):
        return {}

    def analyze(self, name=None):
        if self.used >= self._budget:
            raise RuntimeError("acquisition budget used up")
        self.used += 1
        return {"analysis": name, "result": {}}

    def __getattr__(self, name):
        raise PermissionError(f"{name} is not available to a submission")


def _load_align(path: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location("candidate", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "align"):
        raise SystemExit(f"{path} has no align(tem, task)")
    return mod.align


def run_mock(candidate: str, seeds: list[int]) -> list[dict]:
    from autopilot.instruments.mock import MockScope

    rows = []
    for seed in seeds:
        scope = MockScope(seed=seed)
        tem = MockTem(scope)
        task = {"id": "mock", "target": {}, "task": "align the mock scope", "budget": MOCK_BUDGET}
        err = None
        try:
            _load_align(candidate)(tem, task)
        except Exception as e:  # the episode is scored as it stands
            err = f"{type(e).__name__}: {e}"
        error = scope.true_error()
        rows.append({
            "seed": seed, "score": round(max(0.0, 100.0 - error), 2), "used": tem.used,
            "error": err, "true_error": round(error, 3),
        })
    return rows


def run_tem(candidate: str, board: str, seeds: list[int]) -> list[dict]:
    kit = REPO / "vendor" / "TEM-view-hackathon-2026"
    for p in (str(kit / "challenges" / "02-auto-alignment"), str(kit / "kit")):
        if p not in sys.path:
            sys.path.insert(0, p)
    import evaluate as ev  # the kit's own scorer (vendored, git-ignored)
    import temview_kit as tk

    m = tk.connect()
    rows = []
    try:
        for seed in seeds:
            m.set(kV=200)
            info = m.challenge(board, seed=seed)
            public = {"id": board, "target": info["target"], "task": info["task"], "budget": ev.BUDGET[board]}
            used, err = ev.run_episode(m, str(Path(candidate).resolve()), public, ev.BUDGET[board], ev.TIME_S[board])
            sc = m.score()
            m.end_challenge()
            rows.append({
                "seed": seed, "score": sc["score"], "success": sc["success"], "used": used,
                "error": err, "metrics": sc,
            })
    finally:
        m.close()
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--board", required=True)
    ap.add_argument("--seeds", required=True, help="comma-separated")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",") if s]
    result = {"board": a.board, "seeds": seeds, "episodes": None, "error": None}
    try:
        if a.board == "mock":
            result["episodes"] = run_mock(a.candidate, seeds)
        elif a.board in ("tem-focus-stig", "corrector-ronch"):
            result["episodes"] = run_tem(a.candidate, a.board, seeds)
        else:
            raise ValueError(f"unknown board {a.board!r}")
    except Exception:
        result["error"] = traceback.format_exc(limit=8)
    Path(a.out).write_text(json.dumps(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
