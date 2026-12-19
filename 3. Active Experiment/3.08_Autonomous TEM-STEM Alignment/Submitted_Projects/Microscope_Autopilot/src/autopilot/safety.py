"""Safety gate: every instrument command is checked before it is sent.

Rules are plain data. A knob with no limit is blocked, so a new knob has to be added
here on purpose. The gate also enforces the acquisition budget of the board.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Limit:
    lo: float
    hi: float
    max_step: float | None = None   # largest allowed change in one command


@dataclass(frozen=True)
class Verdict:
    allowed: bool
    reason: str = ""

    @property
    def label(self) -> str:
        return "allowed" if self.allowed else f"blocked: {self.reason}"


class SafetyGate:
    def __init__(self, limits: dict[str, Limit], max_acquisitions: int | None = None):
        self.limits = dict(limits)
        self.max_acquisitions = max_acquisitions
        self.acquisitions = 0

    def check_set(self, knobs: dict[str, float], current: dict[str, float] | None = None) -> Verdict:
        current = current or {}
        for name, value in knobs.items():
            limit = self.limits.get(name)
            if limit is None:
                return Verdict(False, f"unknown knob {name!r}")
            try:
                value = float(value)
            except (TypeError, ValueError):
                return Verdict(False, f"{name} is not a number")
            if value != value or value in (float("inf"), float("-inf")):
                return Verdict(False, f"{name} is not finite")
            if not (limit.lo <= value <= limit.hi):
                return Verdict(False, f"{name}={value:g} outside [{limit.lo:g}, {limit.hi:g}]")
            if limit.max_step is not None and name in current:
                step = abs(value - float(current[name]))
                if step > limit.max_step:
                    return Verdict(False, f"{name} step {step:g} exceeds {limit.max_step:g}")
        return Verdict(True)

    def check_acquire(self) -> Verdict:
        if self.max_acquisitions is not None and self.acquisitions >= self.max_acquisitions:
            return Verdict(False, f"acquisition budget {self.max_acquisitions} used up")
        return Verdict(True)

    def count_acquisition(self) -> None:
        self.acquisitions += 1

    @property
    def remaining(self) -> int | None:
        if self.max_acquisitions is None:
            return None
        return self.max_acquisitions - self.acquisitions
