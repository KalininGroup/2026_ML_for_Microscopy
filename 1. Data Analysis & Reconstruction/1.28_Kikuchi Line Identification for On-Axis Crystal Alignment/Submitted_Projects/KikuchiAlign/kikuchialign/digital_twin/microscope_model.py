"""Virtual double-tilt stage with HIDDEN imperfections. Only alpha and beta exist here; the image is drawn by the caller."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kikuchialign.mechanics.coordinate_frames import Z
from kikuchialign.mechanics.rotation_model import StageRotation


@dataclass
class Hidden:
    """Everything the analysis does not know."""
    U: np.ndarray = field(default_factory=lambda: np.eye(3))      # crystal -> holder
    zone: np.ndarray = field(default_factory=lambda: Z.copy())    # target direction, crystal Cartesian
    stage: StageRotation = field(default_factory=StageRotation)
    backlash: float = 0.0                                          # rad, dead zone when a tilt reverses
    stage_noise: float = 0.0                                       # rad, per move


class VirtualMicroscope:
    def __init__(self, hidden: Hidden, start, rng):
        self.h, self.rng, self.n_obs = hidden, rng, 0
        self.cmd = np.array(start, float)                          # what the stage reads
        self.real = self.cmd.copy()                                # where it really is

    def true_residual(self) -> float:
        """For scoring only."""
        n = self.h.stage.R(*self.real) @ self.h.U @ self.h.zone
        return float(np.arctan2(np.hypot(n[0], n[1]), n[2]))

    def stage(self) -> tuple[float, float]:
        return float(self.cmd[0]), float(self.cmd[1])

    def move(self, alpha: float, beta: float) -> None:
        new = np.array([alpha, beta], float)
        for i in np.flatnonzero(np.abs(new - self.cmd) > 1e-9):
            self.real[i] = new[i] - self.h.backlash / 2 * np.sign(new[i] - self.cmd[i]) + self.rng.normal(0, self.h.stage_noise)
        self.cmd = new
