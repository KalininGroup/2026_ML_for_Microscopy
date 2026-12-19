"""Full orientation U (crystal -> holder at zero tilt) and navigation to other zone axes.

One pole alone fixes two of the three angles of U. It is enough to bring THAT pole onto the beam, and for nothing else.
The third angle needs a second, non-parallel piece of information: the directions of the indexed bands.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from kikuchialign.digital_twin.crystal_model import Crystal
from kikuchialign.mechanics.coordinate_frames import angle_between
from kikuchialign.mechanics.inverse_kinematics import IKResult, TiltLimits, solve
from kikuchialign.mechanics.rotation_model import StageRotation


@dataclass
class Target:
    uvw: tuple
    result: IKResult
    angle_from_beam: float        # rad


def holder_orientation(R_lab, stage: StageRotation, alpha: float, beta: float) -> np.ndarray:
    return stage.R(alpha, beta).T @ R_lab


def navigate(U, crystal: Crystal, uvw, stage: StageRotation, limits: TiltLimits, now=(0.0, 0.0), equivalents: bool = True) -> list[Target]:
    """Reachable members of the zone family first (shortest move first), then the others with the reason."""
    out = []
    for z in (crystal.zone_family(uvw) if equivalents else [tuple(uvw)]):
        c = U @ crystal.direction(z)
        r = solve(c, stage, limits, now)
        out.append(Target(tuple(z), r, float(angle_between(stage.R(*now) @ c, [0, 0, 1]))))
    return sorted(out, key=lambda t: (t.result.status != "ok", np.hypot(t.result.alpha - now[0], t.result.beta - now[1]) if t.result.status == "ok" else t.angle_from_beam))
