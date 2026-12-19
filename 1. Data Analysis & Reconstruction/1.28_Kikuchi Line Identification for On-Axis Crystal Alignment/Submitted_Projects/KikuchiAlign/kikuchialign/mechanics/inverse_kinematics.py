"""Which (alpha, beta) brings a holder-frame direction g onto the beam:  R(alpha, beta) g = z.  Radians only.

Closed form for any two non-parallel axes (Paden-Kahan sub-problem 2): zero, one or two solutions.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .coordinate_frames import Z, angle_between, unit
from .rotation_model import StageRotation

wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi


@dataclass
class TiltLimits:
    """Mechanical range. `polygon` (alpha, beta vertices, rad) describes coupled limits such as a round allowed area."""
    alpha: tuple = (-np.radians(30), np.radians(30))
    beta: tuple = (-np.radians(30), np.radians(30))
    polygon: np.ndarray | None = None

    def allows(self, a: float, b: float) -> bool:
        if not (self.alpha[0] - 1e-12 <= a <= self.alpha[1] + 1e-12 and self.beta[0] - 1e-12 <= b <= self.beta[1] + 1e-12):
            return False
        if self.polygon is None:
            return True
        p, inside = np.asarray(self.polygon), False
        for (x1, y1), (x2, y2) in zip(p, np.roll(p, -1, axis=0)):
            if (y1 > b) != (y2 > b) and a < (x2 - x1) * (b - y1) / (y2 - y1) + x1:
                inside = not inside
        return inside


@dataclass
class IKResult:
    status: str                                   # "ok", "unreachable", "singular", "no solution"
    alpha: float = float("nan")
    beta: float = float("nan")
    residual: float = float("nan")                # rad between R g and z
    branches: list = field(default_factory=list)  # every mathematical solution, reachable or not
    note: str = ""


def _angle_about(axis, p, q):
    """Rotation angle about `axis` that takes the projection of p onto that of q."""
    p, q = p - axis * (axis @ p), q - axis * (axis @ q)
    return np.arctan2(axis @ np.cross(p, q), p @ q)


def analytic_general(g, stage: StageRotation, singular_tol: float = 1e-9):
    """Outer axis o, inner axis i: exp(o t1) exp(i t2) g = z. The common vector c = exp(i t2) g = exp(-o t1) z
    has o.c = o.z and i.c = i.g. Writing c = x o + y i + w (o x i) gives x, y linearly and w up to its sign."""
    g, a, b = unit(g), unit(stage.alpha_axis), unit(stage.beta_axis)
    o, i = (a, b) if stage.alpha_outer else (b, a)
    k = o @ i
    s2 = 1 - k * k
    if s2 < 1e-12:
        raise ValueError("The two tilt axes are parallel: this is not a double-tilt holder.")
    if np.linalg.norm(np.cross(i, g)) < singular_tol:
        return [], True
    p, q = o @ Z, i @ g
    x, y = (p - k * q) / s2, (q - k * p) / s2
    w2 = (1 - x * x - y * y - 2 * x * y * k) / s2
    if w2 < -1e-12:
        return [], False                          # mathematically impossible: can happen for non-orthogonal axes
    out = []
    for w in {np.sqrt(max(w2, 0)), -np.sqrt(max(w2, 0))}:
        c = x * o + y * i + w * np.cross(o, i)
        outer, inner = -_angle_about(o, Z, c), _angle_about(i, g, c)
        al, be = (outer, inner) if stage.alpha_outer else (inner, outer)
        out.append((wrap(stage.sign_alpha * al), wrap(stage.sign_beta * be)))
    return out, False


def solve(g, stage: StageRotation, limits: TiltLimits, now=(0.0, 0.0)) -> IKResult:
    """The reachable branch closest to the present setting, or a clear statement that there is none."""
    sol, singular = analytic_general(g, stage)
    if singular:
        return IKResult("singular", note="The direction lies along the inner tilt axis. That axis cannot move it.")
    if not sol:
        return IKResult("no solution", note="No combination of the two tilts brings this direction onto the beam.")
    ok = [s for s in sol if limits.allows(*s)]
    if not ok:
        near = min(sol, key=lambda s: np.hypot(*s))
        return IKResult("unreachable", *near, branches=sol,
                        note=f"Needs alpha {np.degrees(near[0]):+.1f}, beta {np.degrees(near[1]):+.1f} deg, outside the stage limits.")
    a, b = min(ok, key=lambda s: np.hypot(s[0] - now[0], s[1] - now[1]))
    return IKResult("ok", a, b, float(angle_between(stage.R(a, b) @ g, Z)), sol)
