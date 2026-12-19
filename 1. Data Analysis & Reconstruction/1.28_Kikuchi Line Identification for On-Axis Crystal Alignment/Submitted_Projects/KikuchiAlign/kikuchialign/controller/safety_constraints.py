"""Hard limits that every proposed movement passes through. Real movements are refused unless somebody enables them."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kikuchialign.mechanics.inverse_kinematics import TiltLimits


class MovementRefused(RuntimeError):
    pass


@dataclass
class Safety:
    tilt: TiltLimits = field(default_factory=TiltLimits)
    max_tilt_step: float = np.radians(5.0)               # rad per move
    hardware_enabled: bool = False                       # never set by this program

    def check(self, now, new) -> None:
        a, b = new
        if not np.all(np.isfinite([a, b])):
            raise MovementRefused("the proposed tilt is not a number")
        if not self.tilt.allows(a, b):
            raise MovementRefused(f"alpha {np.degrees(a):+.2f}, beta {np.degrees(b):+.2f} deg is outside the stage limits")
        if np.hypot(a - now[0], b - now[1]) > self.max_tilt_step * 1.0001:
            raise MovementRefused("the tilt step is larger than allowed in one move")
