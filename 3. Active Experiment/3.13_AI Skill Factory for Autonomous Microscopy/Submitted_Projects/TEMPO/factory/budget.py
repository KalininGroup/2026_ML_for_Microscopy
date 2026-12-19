"""Cost ledger (SQLite, reservation-based) and deterministic stopping conditions."""
from __future__ import annotations

import sqlite3
import time
import uuid
from pathlib import Path

from .config import Budget, PRICE_USD_PER_MTOK_INPUT, PRICE_USD_PER_MTOK_OUTPUT


class BudgetExceeded(RuntimeError):
    pass


def estimate_usd(input_tokens: int, output_tokens: int, price_in=PRICE_USD_PER_MTOK_INPUT, price_out=PRICE_USD_PER_MTOK_OUTPUT) -> float:
    """ESTIMATED cost from measured token counts and a configured price (not a billed amount)."""
    return (input_tokens * price_in + output_tokens * price_out) / 1e6


class CostLedger:
    """Reserve worst-case cost before a call, settle with measured tokens after. Survives restarts."""

    def __init__(self, path: Path | str, cap_usd: float):
        self.path, self.cap = str(path), float(cap_usd)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self._db() as db:
            db.execute("CREATE TABLE IF NOT EXISTS calls(id TEXT PRIMARY KEY, created REAL, purpose TEXT, model TEXT,"
                       " status TEXT, usd REAL, input_tokens INTEGER, output_tokens INTEGER)")

    def _db(self):
        return sqlite3.connect(self.path, timeout=10)

    def spent(self) -> float:
        with self._db() as db:
            return float(db.execute("SELECT coalesce(sum(usd),0) FROM calls WHERE status!='void'").fetchone()[0])

    def reserve(self, worst_case_usd: float, purpose: str, model: str) -> str:
        uid = uuid.uuid4().hex
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            used = float(db.execute("SELECT coalesce(sum(usd),0) FROM calls WHERE status!='void'").fetchone()[0])
            if used + worst_case_usd > self.cap:
                raise BudgetExceeded(f"cost cap ${self.cap:.4f} would be exceeded (used ${used:.4f} + reserve ${worst_case_usd:.4f})")
            db.execute("INSERT INTO calls VALUES (?,?,?,?,?,?,?,?)", (uid, time.time(), purpose, model, "reserved", worst_case_usd, None, None))
        return uid

    def settle(self, uid: str, input_tokens: int, output_tokens: int, usd: float):
        with self._db() as db:
            db.execute("UPDATE calls SET status='settled', usd=?, input_tokens=?, output_tokens=? WHERE id=?", (usd, input_tokens, output_tokens, uid))

    def void(self, uid: str):
        with self._db() as db:
            db.execute("UPDATE calls SET status='void', usd=0 WHERE id=?", (uid,))

    def summary(self) -> dict:
        with self._db() as db:
            n, i, o, usd = db.execute("SELECT count(*), coalesce(sum(input_tokens),0), coalesce(sum(output_tokens),0), coalesce(sum(usd),0) FROM calls WHERE status='settled'").fetchone()
        return dict(calls=n, input_tokens=i, output_tokens=o, estimated_usd=usd, cap_usd=self.cap)


class StopMonitor:
    """Evaluates the six configurable stop conditions. Pure Python; the model has no say."""

    def __init__(self, budget: Budget, clock=time.monotonic):
        self.b, self.clock = budget, clock
        self.t0 = clock()
        self.iterations = 0
        self.non_improving = 0
        self.repeats = 0
        self.best = None
        self.converged = False
        self.cost = 0.0

    def state(self) -> dict:
        return dict(iterations=self.iterations, non_improving=self.non_improving, repeats=self.repeats, best=self.best,
                    converged=self.converged, elapsed_s=self.clock() - self.t0)

    def load(self, st: dict):
        self.iterations, self.non_improving = st.get("iterations", 0), st.get("non_improving", 0)
        self.repeats, self.best, self.converged = st.get("repeats", 0), st.get("best"), st.get("converged", False)
        self.t0 = self.clock() - st.get("elapsed_s", 0.0)

    def record(self, *, duplicate: bool = False, score: float | None = None, promoted: bool = False, target_met: bool = False):
        self.iterations += 1
        if duplicate:
            self.repeats += 1
            return
        self.repeats = 0
        if score is not None:
            if self.best is None or score > self.best + self.b.min_improvement:
                self.best, self.non_improving = score, 0
            else:
                self.non_improving += 1
        if target_met:
            self.converged = True

    def check(self, spent_usd: float = 0.0) -> str | None:
        b = self.b
        if self.converged:
            return "converged"
        if self.iterations >= b.max_iterations:
            return "max_iterations"
        if spent_usd >= b.max_cost_usd:
            return "max_cost"
        if self.clock() - self.t0 >= b.max_wall_s:
            return "max_wall_time"
        if self.repeats >= b.max_repeats:
            return "repeated_candidates"
        if self.non_improving >= b.patience:
            return "no_improvement"
        return None
