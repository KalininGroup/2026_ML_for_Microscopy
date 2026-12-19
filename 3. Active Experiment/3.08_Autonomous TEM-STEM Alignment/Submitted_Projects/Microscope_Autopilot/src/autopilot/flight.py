"""Flight controller: wraps an instrument so every command passes the gate and is logged.

A skill receives the controller in place of the instrument. It looks the same
(set / acquire / state), but nothing reaches the instrument without a gate verdict
and a ledger row.
"""

from __future__ import annotations

import uuid
from typing import Callable

import numpy as np

from .ledger import Ledger
from .safety import SafetyGate


class Blocked(RuntimeError):
    """Raised when the safety gate refuses a command."""


class FlightController:
    def __init__(
        self,
        instrument,
        gate: SafetyGate,
        ledger: Ledger,
        board: str,
        seed: int | None = None,
        run_id: str | None = None,
    ):
        self.instrument = instrument
        self.gate = gate
        self.ledger = ledger
        self.board = board
        self.seed = seed
        self.run_id = run_id or uuid.uuid4().hex[:12]
        self.name = getattr(instrument, "name", board)

    def _log(self, command: dict, gate_label: str, **extra) -> None:
        self.ledger.record(
            run_id=self.run_id, board=self.board, seed=self.seed, kind="no-model",
            command=command, gate=gate_label, **extra,
        )

    def set(self, **knobs: float) -> None:
        verdict = self.gate.check_set(knobs, self.instrument.state())
        self._log({"set": knobs}, verdict.label)
        if not verdict.allowed:
            raise Blocked(verdict.reason)
        self.instrument.set(**knobs)

    def acquire(self) -> np.ndarray:
        verdict = self.gate.check_acquire()
        self._log({"acquire": True}, verdict.label)
        if not verdict.allowed:
            raise Blocked(verdict.reason)
        self.gate.count_acquisition()
        return self.instrument.acquire()

    def state(self) -> dict[str, float]:
        return self.instrument.state()

    def fly(self, skill: Callable, score: Callable[[], float] | None = None, **skill_kwargs) -> dict:
        """Run one skill. `score` is an outside scorer (never visible to the skill)."""
        before = score() if score else None
        result = skill(self, **skill_kwargs)
        after = score() if score else None
        self.ledger.record(
            run_id=self.run_id, board=self.board, seed=self.seed, kind="no-model",
            command={"skill": getattr(skill, "__name__", "skill")},
            score_before=before, score_after=after, note="flight summary",
        )
        return {"run_id": self.run_id, "score_before": before, "score_after": after, **result}
