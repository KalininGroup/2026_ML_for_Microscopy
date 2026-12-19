"""Tournament: plan strategies, write candidates, score them, repair failures, keep a leaderboard.

All model calls go through Router (tagged with board + label). Every candidate — accepted,
rejected or repaired — is saved under runs/foundry/<run_id>/candidates/.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..router import Router
from . import prompts, static_check
from .runner import run_candidate


def extract_code(text: str) -> str | None:
    """The first ```python (or plain ```) fenced block, else None.

    Tolerates a truncated response: an opening fence with no closer is taken to the end
    of the text (writers that hit the token cap get cut mid-file).
    """
    if not text:
        return None
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*)", text, re.DOTALL)
    if m:
        code = m.group(1).strip()
        return code if "def align" in code else None
    return text.strip() if "def align" in text else None


def extract_strategies(text: str, want: int) -> list[dict]:
    """A JSON array from the planner; falls back to one strategy from the raw text."""
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, list) and parsed and all(isinstance(x, dict) for x in parsed):
                return parsed[:want]
        except json.JSONDecodeError:
            pass
    return [{"name": "default", "idea": text.strip()[:300]}]


@dataclass
class Candidate:
    id: str
    strategy: str
    round: int
    code: str
    status: str = "pending"          # pending | rejected | scored | error
    scores: dict = field(default_factory=dict)
    acquisitions: dict = field(default_factory=dict)
    mean_score: float | None = None
    mean_acquisitions: float | None = None
    error: str | None = None
    static_errors: list = field(default_factory=list)
    parent: str | None = None
    wall_s: float | None = None
    path: str = ""

    def row(self) -> dict:
        return {k: getattr(self, k) for k in (
            "id", "strategy", "round", "status", "mean_score", "mean_acquisitions",
            "scores", "acquisitions", "error", "static_errors", "parent", "wall_s", "path",
        )}


def _feedback(cand: Candidate) -> str:
    if cand.static_errors:
        return "Static check rejected the code:\n" + "\n".join(cand.static_errors)
    if cand.status == "error":
        return f"The code failed to run or timed out:\n{cand.error}"
    if cand.error:  # scored, but some episodes errored
        return f"Some episodes errored:\n{cand.error}\nmean score so far: {cand.mean_score}"
    return f"The score is weak (mean {cand.mean_score} over seeds {sorted(cand.scores)}). Improve it."


class Tournament:
    def __init__(
        self,
        router: Router,
        board: str,
        seeds: list[int],
        *,
        out_root: str | Path = "runs/foundry",
        n_strategies: int = 3,
        n_candidates: int = 2,
        rounds: int = 2,
        timeout_s: float | None = None,
        run: Callable = run_candidate,
    ):
        self.router = router
        self.board = board
        self.seeds = list(seeds)
        self.out_root = Path(out_root)
        self.n_strategies = n_strategies
        self.n_candidates = n_candidates
        self.rounds = rounds
        self.timeout_s = timeout_s
        self._run = run
        self.run_id = f"{board}-{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:6]}"
        self.out_dir = self.out_root / self.run_id
        self.candidates: list[Candidate] = []

    # -- model-mediated steps ------------------------------------------------

    def plan(self) -> list[dict]:
        result = self.router.call(
            "physics_planner", prompts.strategy_messages(self.board, self.n_strategies),
            board=self.board, label="plan",
        )
        return extract_strategies(result.text, self.n_strategies)

    def write(self, strategy: dict, idx: int) -> Candidate:
        result = self.router.call(
            "skill_writer", prompts.writer_messages(self.board, strategy),
            board=self.board, label=f"write:{strategy.get('name', 'default')}:{idx}",
        )
        code = extract_code(result.text)
        cand = self._new_candidate(strategy.get("name", "default"), code or "")
        if code is None:
            cand.static_errors = [f"no code in response (len={len(result.text)}): {result.text[:120]!r}"]
        return cand

    def repair(self, cand: Candidate, rnd: int) -> Candidate:
        result = self.router.call(
            "skill_fixer", prompts.fixer_messages(self.board, cand.code, _feedback(cand)),
            board=self.board, label=f"fix:{cand.id}",
        )
        code = extract_code(result.text)
        child = self._new_candidate(cand.strategy, code or "", round=rnd, parent=cand.id)
        if code is None:
            child.static_errors = [f"no code in response (len={len(result.text)}): {result.text[:120]!r}"]
        return child

    # -- candidate lifecycle -------------------------------------------------

    def _new_candidate(self, strategy: str, code: str, round: int = 0, parent: str | None = None) -> Candidate:
        cand = Candidate(
            id=f"r{round}-{uuid.uuid4().hex[:6]}", strategy=strategy, round=round, code=code, parent=parent,
        )
        self.candidates.append(cand)
        return cand

    def _save(self, cand: Candidate) -> None:
        cdir = self.out_dir / "candidates"
        cdir.mkdir(parents=True, exist_ok=True)
        path = cdir / f"{cand.id}.py"
        path.write_text(cand.code, encoding="utf-8")
        cand.path = str(path)

    def score(self, cand: Candidate) -> Candidate:
        """Static check, then run. Rejected candidates are never executed."""
        self._save(cand)
        if not cand.code.strip():
            cand.status = "rejected"
            if not cand.static_errors:
                cand.static_errors = ["no code found in the model response"]
            return cand
        ok, errors = static_check.check(cand.code)
        if not ok:
            cand.status, cand.static_errors = "rejected", errors
            return cand
        result = self._run(cand.code, self.board, self.seeds, timeout_s=self.timeout_s)
        cand.status = result["status"]
        cand.scores = result["scores"]
        cand.acquisitions = result["acquisitions"]
        cand.mean_score = result["mean_score"]
        cand.mean_acquisitions = result["mean_acquisitions"]
        cand.error = result["error"]
        cand.wall_s = result["wall_s"]
        return cand

    # -- the loop ------------------------------------------------------------

    def run(self) -> dict:
        strategies = self.plan()
        for strategy in strategies:
            for idx in range(self.n_candidates):
                self.score(self.write(strategy, idx))
        for rnd in range(1, self.rounds + 1):
            best = self.best()
            # repair original candidates that crashed, or scored below the best; rejected
            # (rule-breaking) candidates are dropped, not repaired
            targets = [
                c for c in self.candidates
                if c.status in ("error", "scored") and c.parent is None
                and (c.status == "error" or c.error is not None
                     or (best is not None and c.mean_score is not None
                         and c.mean_score < best.mean_score))
            ]
            if not targets:
                break
            for cand in targets:
                self.score(self.repair(cand, rnd))
        return self.save()

    def best(self) -> Candidate | None:
        scored = [c for c in self.candidates if c.status == "scored" and c.mean_score is not None]
        if not scored:
            return None
        return max(scored, key=lambda c: (c.mean_score, -(c.mean_acquisitions or 1e9)))

    def save(self) -> dict:
        best = self.best()
        board_data = {
            "run_id": self.run_id,
            "board": self.board,
            "seeds": self.seeds,
            "config": {
                "n_strategies": self.n_strategies, "n_candidates": self.n_candidates,
                "rounds": self.rounds, "timeout_s": self.timeout_s,
            },
            "ledger": str(self.router.ledger.path),
            "leaderboard": sorted(
                (c.row() for c in self.candidates),
                key=lambda r: (-(r["mean_score"] if r["mean_score"] is not None else -1e9),
                               r["mean_acquisitions"] if r["mean_acquisitions"] is not None else 1e9),
            ),
            "best": best.row() if best else None,
        }
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "leaderboard.json").write_text(json.dumps(board_data, indent=1), encoding="utf-8")
        return board_data
