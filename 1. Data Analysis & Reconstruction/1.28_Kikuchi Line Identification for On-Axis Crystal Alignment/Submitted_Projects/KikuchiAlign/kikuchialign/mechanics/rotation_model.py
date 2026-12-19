"""Orientation part of a double-tilt holder: two nested rotations about arbitrary axes. Radians only.

    R(alpha, beta) = exp(s_a alpha [a]x) exp(s_b beta [b]x)

alpha is the OUTER rotation (the goniometer turns the whole rod), beta the INNER one (the cradle in the rod tip),
so the beta axis is carried along by alpha. a and b are the axis directions in LAB at zero tilt. For an ideal holder
a = x, b = y. Non-orthogonal axes, reversed signs and the opposite nesting are parameters, not assumptions.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .coordinate_frames import unit


def skew(v):
    x, y, z = v
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], float)


def rotation(axis, angle_rad: float) -> np.ndarray:
    """Rodrigues formula."""
    K = skew(unit(axis))
    return np.eye(3) + np.sin(angle_rad) * K + (1 - np.cos(angle_rad)) * K @ K


@dataclass(frozen=True)
class StageRotation:
    alpha_axis: tuple = (1.0, 0.0, 0.0)
    beta_axis: tuple = (0.0, 1.0, 0.0)
    sign_alpha: int = 1
    sign_beta: int = 1
    alpha_outer: bool = True

    @classmethod
    def with_skew(cls, gamma_rad: float, **kw) -> "StageRotation":
        """Axes that enclose 90 deg + gamma, beta axis still in the specimen plane."""
        return cls(beta_axis=(-np.sin(gamma_rad), np.cos(gamma_rad), 0.0), **kw)

    def parts(self, alpha, beta):
        return rotation(self.alpha_axis, self.sign_alpha * alpha), rotation(self.beta_axis, self.sign_beta * beta)

    def R(self, alpha: float, beta: float) -> np.ndarray:
        A, B = self.parts(alpha, beta)
        return A @ B if self.alpha_outer else B @ A

    def directions(self, Y, g) -> np.ndarray:
        """R(alpha, beta) g for many settings at once, shape (n, 3). Same result as a loop over `R`."""
        Y, g = np.asarray(Y, float), np.asarray(g, float)

        def turn(v, axis, t):                        # Rodrigues for one angle per row
            u, c, s = unit(axis), np.cos(t)[:, None], np.sin(t)[:, None]
            return v * c + np.cross(u, v) * s + (v @ u)[:, None] * u * (1 - c)

        first, second = (("beta", "alpha") if self.alpha_outer else ("alpha", "beta"))
        v = np.broadcast_to(g, (len(Y), 3))
        for k in (first, second):
            v = turn(v, self.alpha_axis, self.sign_alpha * Y[:, 0]) if k == "alpha" else turn(v, self.beta_axis, self.sign_beta * Y[:, 1])
        return v

    def jacobian(self, alpha: float, beta: float, n_lab) -> np.ndarray:
        """2x2 d(n_x, n_y)/d(alpha, beta) for a direction that now points along n_lab."""
        A, B = self.parts(alpha, beta)
        wa, wb = self.sign_alpha * unit(self.alpha_axis), self.sign_beta * unit(self.beta_axis)
        if self.alpha_outer:
            wb = A @ wb
        else:
            wa = B @ wa
        return np.stack([np.cross(wa, n_lab)[:2], np.cross(wb, n_lab)[:2]], axis=1)
