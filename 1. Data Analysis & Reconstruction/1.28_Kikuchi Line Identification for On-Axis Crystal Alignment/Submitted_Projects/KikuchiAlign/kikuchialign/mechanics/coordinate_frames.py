"""Coordinate frames.

Frames (all right-handed except the detector)
---------------------------------------------
LAB       z along the optic axis, x along the alpha tilt axis at its nominal direction. Fixed to the microscope.
DETECTOR  column (right) and row (DOWN), pixels. Left-handed as stored, hence the explicit row flip in `optics`.
HOLDER    fixed to the innermost (beta) stage. Coincides with LAB at alpha = beta = 0.
CRYSTAL   Cartesian: x along a, y in the a-b plane, z along c*. U maps CRYSTAL -> HOLDER.

Chain for a crystal direction c:   n_lab = R(alpha, beta) @ U @ c
"""
from __future__ import annotations

import numpy as np

Z = np.array([0.0, 0.0, 1.0])


def unit(v):
    v = np.asarray(v, float)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    if np.any(n < 1e-300):
        raise ValueError("a zero vector has no direction")
    return v / n


def angle_between(a, b):
    """Angle in radians, accurate near 0 and pi (atan2 instead of arccos)."""
    a, b = unit(a), unit(b)
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))
