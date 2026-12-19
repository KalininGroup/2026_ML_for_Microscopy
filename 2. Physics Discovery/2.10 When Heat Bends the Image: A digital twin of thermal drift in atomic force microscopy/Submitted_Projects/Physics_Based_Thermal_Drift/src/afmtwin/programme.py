"""Stage temperature programmes (setpoint, as temperature rise above ambient in K)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Programme:
    """Piecewise-linear setpoint defined by breakpoints (t [s], dT [K])."""

    name: str
    t_knots: np.ndarray
    dT_knots: np.ndarray
    hold_windows: list = field(default_factory=list)  # [(t_start, t_end)] of constant-T holds

    @property
    def duration(self) -> float:
        return float(self.t_knots[-1])

    def setpoint(self, t):
        return np.interp(t, self.t_knots, self.dT_knots)

    def describe(self) -> str:
        return f"{self.name}: knots t={list(np.round(self.t_knots/60,1))} min, dT={list(self.dT_knots)} K"


def heat_hold_cool(
    name: str,
    dT_hold: float = 40.0,
    rate_K_per_min: float = 4.0,
    hold_min: float = 30.0,
    cool_rate_K_per_min: float = 4.0,
    pre_min: float = 5.0,
    post_min: float = 60.0,
    cycles: int = 1,
    gap_min: float = 0.0,
) -> Programme:
    """Heating ramp -> constant hold -> cooling ramp (optionally repeated)."""
    t = [0.0]
    T = [0.0]
    now = pre_min * 60
    t.append(now); T.append(0.0)
    holds = []
    for c in range(cycles):
        now += dT_hold / rate_K_per_min * 60
        t.append(now); T.append(dT_hold)
        h0 = now
        now += hold_min * 60
        t.append(now); T.append(dT_hold)
        holds.append((h0, now))
        now += dT_hold / cool_rate_K_per_min * 60
        t.append(now); T.append(0.0)
        if c < cycles - 1 and gap_min > 0:
            now += gap_min * 60
            t.append(now); T.append(0.0)
    now += post_min * 60
    t.append(now); T.append(0.0)
    return Programme(name, np.array(t), np.array(T, dtype=float), holds)


def standard_programmes() -> dict:
    """Programmes used throughout the project.

    A  -- calibration (the only programme used to fit / select model parameters)
    B  -- held-out: slower heating, lower plateau, longer hold
    C  -- held-out: two repeated cycles of A (reproducibility, hysteresis)
    D  -- held-out: fast ramp to a higher plateau with a short hold (extrapolation)
    """
    return {
        "A": heat_hold_cool("A_calibration", 40, 4.0, 30, 4.0, 5, 60),
        "B": heat_hold_cool("B_slow_long_hold", 30, 1.5, 60, 2.0, 5, 50),
        "C": heat_hold_cool("C_two_cycles", 40, 4.0, 30, 4.0, 5, 40, cycles=2, gap_min=40),
        "D": heat_hold_cool("D_fast_high_short", 50, 10.0, 15, 5.0, 5, 60),
    }
