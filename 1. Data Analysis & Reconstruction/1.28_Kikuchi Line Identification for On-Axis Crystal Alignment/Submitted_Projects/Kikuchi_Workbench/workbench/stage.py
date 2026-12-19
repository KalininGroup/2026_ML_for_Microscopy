"""Stage moves and crystal directions from a zone-axis position in the image.

Frames (all right-handed, unit vectors):
  lab   x = stage beta direction, y = stage alpha direction, z = beam, towards the camera.
        Pixels map to lab directions through the detector rotation (Calibration.stage).
  stage The workbook model, optics.stage_matrix: lab = Rx(-alpha) Ry(-beta) specimen.
A move from (alpha0, beta0) to (alpha0 + d_alpha, beta0 + d_beta) turns every lab direction v
into S v with S = stage(alpha0 + d_alpha, beta0 + d_beta) stage(alpha0, beta0)^T.
Without current tilts alpha0 = beta0 = 0.

Beta sign: the model's beta is +beta when "the pattern moves right when beta rises" (assumed),
and -beta when reversed. Conversion happens only at the boundary (user_to_model / model_to_user).

Taken from zone_axis_finder/geometry.py of the project; extended from the [110] axis of a cubic
crystal to any axis of any crystal.
"""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from math import gcd

import numpy as np

from .calibration import CAL, MAX_SCALE, Calibration
from .crystal import Crystal, gaas
from .fitting import theory_frame
from .optics import rot_z, stage_matrix, tilts_from_vectors

MAX_INDEX = 3  # largest |u|, |v|, |w| for "nearest low-index" and for nearby zone axes
NEARBY_DEG = 36.0  # nearby zone axes are listed up to this angle from the beam (<111> lies 35.3 deg from <110>)
# Index relabellings that leave the [110] band set of a zinc blende or diamond crystal unchanged. The
# 180 deg turn is about the found [110] axis, not the beam: before the correction the two differ by the tilt.
EQUIVALENT = {
    "as computed": np.eye(3),
    "turned 180° about the found [110] axis": np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float),
    "mirror across (1-10)": np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], float),
    "mirror across (001)": np.diag([1.0, 1.0, -1.0]),
}
CANDIDATES = np.array([uvw for uvw in product(range(-MAX_INDEX, MAX_INDEX + 1), repeat=3) if gcd(*uvw) == 1])


def user_to_model(alpha: float, beta: float, beta_sign: int) -> tuple[float, float]:
    return alpha, beta_sign * beta


model_to_user = user_to_model  # the conversion is its own inverse


def tilts_to_beam(direction, start=(0.0, 0.0)) -> np.ndarray:
    """Model tilts (alpha, beta) that put a lab direction, seen at model tilt `start`, on the beam."""
    specimen = stage_matrix(*start).T @ np.asarray(direction, float)
    return tilts_from_vectors(specimen / np.linalg.norm(specimen))


def move(start, target) -> np.ndarray:
    """Rotation S applied to lab directions by the move from `start` to `target` (model tilts)."""
    return stage_matrix(*target) @ stage_matrix(*start).T


def orientation(cal: Calibration, frame: np.ndarray, centre, pole, pattern_rotation: float, start=(0.0, 0.0)) -> np.ndarray:
    """Crystal to lab rotation (stage axes) when the image was taken; `frame` is fitting.theory_frame of the axis.

    The pattern rotation was calibrated on frames within 0.3 deg of [110], so it fixes the crystal on
    the axis. The stage move from the image to the axis (model tilts, from `start`) is then undone,
    so the axis lies along `pole`.
    """
    d = cal.stage.directions(np.asarray(pole, float), centre)
    s = move(start, tilts_to_beam(d, start))
    return s.T @ rot_z(pattern_rotation - cal.detector_rotation) @ frame


def image_axes(cal: Calibration, centre) -> dict[str, np.ndarray]:
    """Lab directions along the beam, image right and image up (row numbers grow downwards)."""
    inverse = np.linalg.inv(cal.stage.matrix)
    out = {"beam": np.array([0.0, 0.0, 1.0])}
    for name, step in (("image right", (1.0, 0.0)), ("image up", (0.0, -1.0))):
        t = inverse @ np.array(step)
        out[name] = np.r_[t, 0.0] / np.linalg.norm(t)
    return out


def nearest_index(direction, crystal: Crystal) -> tuple[list[int], float]:
    """Nearest signed low-index [uvw] and its angle in degrees, for a direction in Cartesian crystal axes."""
    unit = np.asarray(direction, float) / np.linalg.norm(direction)
    cosines = crystal.direction(CANDIDATES) @ unit
    best = int(cosines.argmax())
    return [int(i) for i in CANDIDATES[best]], float(np.degrees(np.arccos(np.clip(cosines[best], -1, 1))))


def described(direction, crystal: Crystal) -> dict:
    """A crystal direction as scaled indices (largest component 1) and the nearest low-index [uvw]."""
    uvw, deviation = nearest_index(direction, crystal)
    precise = np.linalg.solve(crystal.direct, np.asarray(direction, float))
    return dict(precise=[round(float(v), 4) for v in precise / np.abs(precise).max()], nearest=uvw, deviation_deg=round(deviation, 3))


def _targets(cal: Calibration, centre, start, beta_sign):
    def target_of(pixel, geometry=cal.stage) -> np.ndarray:
        """User tilts that put the direction of a pixel on the beam."""
        return np.array(model_to_user(*tilts_to_beam(geometry.directions(np.asarray(pixel, float), centre), start), beta_sign))
    return target_of


def correction(centre, pole, beta_sign: int = 1, current=None, cal: Calibration = CAL) -> tuple[float, float]:
    """Stage move (d_alpha, d_beta) in degrees, user's sign convention, that brings pixel `pole` onto the beam."""
    shown = np.array(current if current is not None else (0.0, 0.0), float)
    delta = _targets(cal, centre, user_to_model(*shown, beta_sign), beta_sign)(pole) - shown
    return float(delta[0]), float(delta[1])


def tilt_deg(centre, pole, cal: Calibration = CAL) -> float:
    """Angle between the beam and the direction of pixel `pole`: how far the crystal is tilted off the zone axis."""
    return float(np.degrees(np.arccos(np.clip(cal.stage.directions(np.asarray(pole, float), centre)[2], -1, 1))))


def zone_axes(crystal: Crystal, u: np.ndarray, found, beta_sign: int = 1, current=None, limit: float = NEARBY_DEG) -> list[dict]:
    """Low-index zone axes within `limit` degrees of the beam, with the stage move to each of them.

    u: crystal to lab rotation from `orientation`. found: the [uvw] the pattern was identified with.
    """
    shown = np.array(current if current is not None else (0.0, 0.0), float)
    start = user_to_model(*shown, beta_sign)
    found = np.asarray(found) // max(gcd(*(int(i) for i in found)), 1)  # [220] is the axis [110]
    out = []
    for uvw, lab in zip(CANDIDATES, crystal.direction(CANDIDATES) @ u.T):
        angle = float(np.degrees(np.arccos(np.clip(lab[2], -1, 1))))
        if lab[2] <= 0 or angle > limit:
            continue
        tilt = np.array(model_to_user(*tilts_to_beam(lab, start), beta_sign))
        out.append(dict(uvw=[int(i) for i in uvw], angle_deg=round(angle, 3),
                        d_alpha=round(float(tilt[0] - shown[0]), 3), d_beta=round(float(tilt[1] - shown[1]), 3),
                        target_alpha=round(float(tilt[0]), 3) if current is not None else None,
                        target_beta=round(float(tilt[1]), 3) if current is not None else None,
                        found=bool(np.array_equal(uvw, found))))
    return sorted(out, key=lambda r: (r["angle_deg"], r["uvw"]))


def report(centre, pole, pattern_rotation: float, beta_sign: int = 1, current=None, cal: Calibration = CAL) -> dict:
    """Corrections, targets, crystal directions and nearby zone axes for a detected [110] axis of a cubic crystal.

    `current` is the optional (alpha, beta) of the stage at which the image was taken, as the user
    reads it. All returned tilts are in the user's sign convention.
    """
    if beta_sign not in (1, -1):
        raise ValueError("beta_sign must be +1 or -1")
    cubic = gaas()  # only its axes are used: the angles are the same for every cubic crystal
    shown = np.array(current if current is not None else (0.0, 0.0), float)
    start = user_to_model(*shown, beta_sign)
    pole = np.asarray(pole, float)
    target_of = _targets(cal, centre, start, beta_sign)
    d_lab = cal.stage.directions(pole, centre)
    target = target_of(pole)
    delta = target - shown
    # Uncertainty 1: position scatter (x, y px) through the numerical Jacobian of the tilts.
    jacobian = np.column_stack([target_of(pole + step) - target_of(pole - step) for step in ((0.5, 0.0), (0.0, 0.5))])
    sd = np.sqrt(jacobian**2 @ np.square(cal.scatter_px))
    # Uncertainty 2: the angular scale may be up to 6% larger than the EMI value.
    wide = target_of(pole, replace(cal.stage, scale=cal.pattern.scale * MAX_SCALE)) - shown

    u = orientation(cal, theory_frame(cubic, (1, 1, 0)), centre, pole, pattern_rotation, start)
    s = move(start, tilts_to_beam(d_lab, start))
    directions = []
    for name, v in image_axes(cal, centre).items():
        before, after = u.T @ v, u.T @ s.T @ v
        directions.append(dict(axis=name, before=described(before, cubic), after=described(after, cubic),
                               equivalent={label: dict(before=described(op @ before, cubic), after=described(op @ after, cubic))
                                           for label, op in EQUIVALENT.items()}))
    return dict(
        beta_sign=beta_sign,
        current=None if current is None else [float(current[0]), float(current[1])],
        d_alpha=float(delta[0]), d_beta=float(delta[1]),
        tilt_deg=tilt_deg(centre, pole, cal),
        tilt_deg_if_scale_6pct=tilt_deg(centre, pole, replace(cal, pattern=replace(cal.pattern, scale=cal.pattern.scale * MAX_SCALE))),
        sd_alpha=float(sd[0]), sd_beta=float(sd[1]),
        d_alpha_if_scale_6pct=float(wide[0]), d_beta_if_scale_6pct=float(wide[1]),
        target_alpha=float(target[0]) if current is not None else None,
        target_beta=float(target[1]) if current is not None else None,
        # The same move with the start taken as zero: shows the alpha-beta coupling that the entered tilt adds.
        zero_start=[float(v) for v in model_to_user(*tilts_to_beam(d_lab), beta_sign)],
        directions=directions, nearby=zone_axes(cubic, u, (1, 1, 0), beta_sign, current),
    )
