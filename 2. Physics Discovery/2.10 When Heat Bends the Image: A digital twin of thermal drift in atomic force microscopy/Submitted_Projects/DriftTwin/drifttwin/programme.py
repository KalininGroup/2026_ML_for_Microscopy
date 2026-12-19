"""Temperature programmes (heat / hold / cool), kept separate from the instrument and twin setup.

A programme is a small JSON file:
    {"name": ..., "T_start_C": 25, "pre_hold_min": 10,
     "steps": [{"ramp_to_C": 60, "rate_C_per_min": 5}, {"hold_min": 45}, ...]}
The setpoint is piecewise linear. The heater only heats (like a resistive AFM heater stage), so
the actual stage temperature can lag a fast cooling ramp; that asymmetry comes from the physics,
not from the programme.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

PROG_DIR = Path(__file__).resolve().parent.parent / "programmes"


@dataclass
class Programme:
    name: str
    T_start_C: float
    pre_hold_min: float
    steps: list = field(default_factory=list)
    role: str = ""

    @classmethod
    def load(cls, name_or_path) -> "Programme":
        p = Path(name_or_path)
        if not p.suffix:
            p = PROG_DIR / f"{name_or_path}.json"
        d = json.loads(p.read_text())
        return cls(name=d["name"], T_start_C=d["T_start_C"], pre_hold_min=d.get("pre_hold_min", 0),
                   steps=d["steps"], role=d.get("role", ""))

    @classmethod
    def simple(cls, setpoint_C=60.0, rate_C_per_min=5.0, hold_min=30.0, cool_rate=None,
               post_min=40.0, T_start_C=25.0, pre_hold_min=10.0, name=None) -> "Programme":
        cool_rate = rate_C_per_min if cool_rate is None else cool_rate
        steps = [{"ramp_to_C": setpoint_C, "rate_C_per_min": rate_C_per_min}, {"hold_min": hold_min},
                 {"ramp_to_C": T_start_C, "rate_C_per_min": cool_rate}, {"hold_min": post_min}]
        return cls(name=name or f"r{rate_C_per_min:g}_h{hold_min:g}", T_start_C=T_start_C,
                   pre_hold_min=pre_hold_min, steps=steps)

    def knots(self):
        """Breakpoints (t [s], T [C]) of the piecewise-linear setpoint, plus segment labels."""
        t, T = [0.0], [self.T_start_C]
        labels = []
        if self.pre_hold_min > 0:
            t.append(self.pre_hold_min * 60.0); T.append(self.T_start_C); labels.append("pre")
        for s in self.steps:
            if "ramp_to_C" in s:
                dT = s["ramp_to_C"] - T[-1]
                dur = abs(dT) / s["rate_C_per_min"] * 60.0 if dT else 0.0
                t.append(t[-1] + dur); T.append(s["ramp_to_C"])
                labels.append("heat" if dT > 0 else "cool")
            else:
                t.append(t[-1] + s["hold_min"] * 60.0); T.append(T[-1])
                labels.append("hold" if T[-1] > self.T_start_C + 0.5 else "rest")
        return np.array(t), np.array(T), labels

    @property
    def duration_s(self) -> float:
        return float(self.knots()[0][-1])

    def setpoint(self, t):
        kt, kT, _ = self.knots()
        return np.interp(t, kt, kT)

    def phase(self, t):
        """Phase label for each time: pre / heat / hold / cool / rest."""
        kt, _, labels = self.knots()
        idx = np.clip(np.searchsorted(kt, np.atleast_1d(t), side="right") - 1, 0, len(labels) - 1)
        return np.array(labels)[idx]

    def to_dict(self):
        return {"name": self.name, "role": self.role, "T_start_C": self.T_start_C,
                "pre_hold_min": self.pre_hold_min, "steps": self.steps}
