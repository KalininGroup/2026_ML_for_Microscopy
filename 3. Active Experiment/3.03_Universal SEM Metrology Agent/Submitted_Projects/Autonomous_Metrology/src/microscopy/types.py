"""Shared contracts between modules. Agree changes here as a team.

Each solver returns a Result. The orchestrator only submits when
result.confidence >= SUBMIT_CONFIDENCE (wrong answer = -100 pts).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Briefing:
    """Parsed from GET /v1/challenges/{id} (semtwin Client.challenge(id))."""

    id: str
    kind: str  # "align" | "locate" | "measure"
    brief: str  # free-text description of the target / feature
    raw: dict = field(default_factory=dict)  # full challenge JSON: budget, scoring, tolerance, locked...

    @classmethod
    def from_challenge(cls, ch: dict) -> Briefing:
        kind = (ch.get("answer_format") or ch.get("answer") or {}).get("type", "")
        return cls(id=ch["id"], kind=kind, brief=ch.get("brief", ""), raw=ch)


@dataclass
class Result:
    answer: dict[str, Any]  # exactly what goes to submit(): {} | {"x","y"} | {"value"}
    confidence: float  # 0..1, calibrated by the harness
    why: str = ""  # one line for the dashboard / judges
    debug: dict = field(default_factory=dict)
