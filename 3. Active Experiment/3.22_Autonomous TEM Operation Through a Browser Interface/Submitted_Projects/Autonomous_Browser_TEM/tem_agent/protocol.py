"""Instrument profiles and operating protocols.

Instrument (instruments/*.yaml): what the operator needs to know about the machine, independent of any task:
    name, url, ui_guide (operator manual), constraints (general safety rules).
Protocol (protocols/*.yaml, or written by the planner for a task): an ordered list of steps with visual success
    criteria, plus task-specific constraints. The instrument's manual and constraints are merged in at run time.

A constraint can be waived for one protocol/task only, and only by the human supervisor (see `waived`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class Step:
    id: str
    title: str
    instruction: str
    success: str
    hold_s: float = 0.0
    max_actions: int = 12
    verify: bool = True
    critical: bool = False
    record: list[str] = field(default_factory=list)   # readouts the operator must report (step output, not
                                                      # judged on screen by the verifier)

    def brief(self, with_record: bool = True) -> str:
        text = f"[{self.id}] {self.title}\nInstruction: {self.instruction.strip()}"
        if with_record and self.record:
            text += ("\nReport these values in `readouts` while they are legible (the harness checks this before "
                     "step_done; they need not be on screen at the end): " + ", ".join(self.record))
        return text


@dataclass
class Instrument:
    name: str
    url: str
    ui_guide: str = ""
    constraints: list[str] = field(default_factory=list)

    @classmethod
    def load(cls, path: str | Path) -> "Instrument":
        data = yaml.safe_load(Path(path).read_text())
        return cls(**{k: data[k] for k in ("name", "url", "ui_guide", "constraints") if k in data})


@dataclass
class Protocol:
    name: str
    objective: str = ""
    steps: list[Step] = field(default_factory=list)
    url: str = ""
    constraints: list[str] = field(default_factory=list)
    ui_guide: str = ""
    waived: list[str] = field(default_factory=list)   # constraints the supervisor allowed to break for this run
    source: str = ""                                    # file it came from, or "planner"

    @classmethod
    def load(cls, path: str | Path) -> "Protocol":
        data = yaml.safe_load(Path(path).read_text()) or {}
        steps = [Step(**s) for s in data.pop("steps", []) or []]
        known = {k: data[k] for k in ("name", "objective", "url", "constraints", "ui_guide") if k in data}
        known.setdefault("name", Path(path).stem)
        return cls(steps=steps, source=str(path), **known)

    def with_instrument(self, inst: Instrument | None) -> "Protocol":
        """Merge the instrument profile in: its manual if the protocol has none, its constraints first."""
        if inst is None:
            return self
        merged = list(inst.constraints) + [c for c in self.constraints if c not in inst.constraints]
        return Protocol(name=self.name, objective=self.objective, steps=self.steps, url=self.url or inst.url,
                        constraints=merged, ui_guide=self.ui_guide or inst.ui_guide, waived=list(self.waived),
                        source=self.source)

    def waive(self, constraint: str):
        if constraint and constraint not in self.waived:
            self.waived.append(constraint)

    def constraints_text(self) -> str:
        lines = [f"  - {c}" for c in self.constraints]
        lines += [f"  - WAIVED by the human supervisor for this task (you MAY do this): {w}" for w in self.waived]
        return "\n".join(lines) or "  (none)"

    def overview(self) -> str:
        lines = [f"Protocol: {self.name}", f"Objective: {self.objective.strip()}", "Steps:"]
        lines += [f"  {i + 1}. [{s.id}] {s.title}" for i, s in enumerate(self.steps)]
        lines += ["Constraints (do not break one without the supervisor's permission; use ask_user):",
                  self.constraints_text()]
        return "\n".join(lines)

    def to_yaml(self, task_constraints_only: list[str] | None = None) -> str:
        """Protocol file in the same format as protocols/*.yaml (instrument manual not repeated)."""
        data = {"name": self.name, "url": self.url, "objective": self.objective,
                "constraints": task_constraints_only if task_constraints_only is not None else self.constraints,
                "steps": [asdict(s) for s in self.steps]}
        if self.waived:
            data["waived_by_supervisor"] = self.waived
        head = ("# Protocol written by the planning agent for a user task.\n"
                "# Re-run it with:  python run_agent.py --protocol <this file>\n")
        return head + yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110)


def load_examples(folder: str | Path | None, limit_chars: int = 9000) -> str:
    """Example protocols, compacted, to show the planner the expected format and level of detail."""
    if not folder or not Path(folder).is_dir():
        return "(no examples)"
    parts = []
    for p in sorted(Path(folder).glob("*.yaml")):
        try:
            pr = Protocol.load(p)
        except Exception:
            continue
        lines = [f"### Example protocol: {pr.name}", f"objective: {pr.objective.strip()}"]
        if pr.constraints:
            lines.append("task constraints: " + " | ".join(pr.constraints))
        for s in pr.steps:
            lines.append(f"- id: {s.id} | title: {s.title} | hold_s: {s.hold_s} | max_actions: {s.max_actions} | "
                         f"critical: {s.critical} | verify: {s.verify}\n  instruction: {s.instruction.strip()}\n"
                         f"  success: {s.success.strip()}" + (f"\n  record: {', '.join(s.record)}" if s.record else ""))
        parts.append("\n".join(lines))
    text = "\n\n".join(parts) or "(no examples)"
    return text[:limit_chars]
