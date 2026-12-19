"""Numerical excerpts from Study 12B slope.py. See sources.json."""

from dataclasses import dataclass
import numpy as np
from .camera import X,Y

PIXEL_SD = .25           # nm, same marker detector as the profile fit

RATE_FLOOR = .015        # nm/s for unmodeled motion and time interpolation

PLANE_EDGE_SD = .20      # nm at 336 nm radius, independently on both axes

@dataclass(frozen=True)
class Rate:
    center: float
    release: int
    value: float
    variance: float
    xyz_cross: np.ndarray
    plane: np.ndarray
    ticks: np.ndarray
    weights: np.ndarray

def observe(raw, visit, position):
    """Extract a rate in nm/s. None declines the rate, leaving XYZ intact."""
    if position is None:
        return None
    raw = np.asarray(raw, float)
    position = np.asarray(position, float)
    ids = np.asarray(visit.rows)
    if raw.shape != (len(ids), 31) or position.shape != (3,):
        raise ValueError("Expected one paid patch and its absolute XYZ fit")
    if not np.isfinite(raw).all() or not np.isfinite(position).all():
        return None
    x, y = X[ids].ravel(), Y[ids].ravel()
    xx, yy = x + position[0], y + position[1]
    hill = 8. * np.exp(-(xx**2 + yy**2) / (2. * 65.**2))
    gx, gy = -xx * hill / 65.**2, -yy * hill / 65.**2
    stamps = visit.pixels
    dt = stamps - visit.center
    ones = np.ones_like(dt)

    # Remove constant height, fitted lateral position and first-order lateral
    # velocity. This retains the component of sample time they cannot explain.
    nuisance = np.column_stack((ones, gx, gy, dt * gx, dt * gy))
    profile = np.column_stack((gx, gy, ones, dt))
    try:
        coeff, _, rank, _ = np.linalg.lstsq(nuisance, dt, rcond=None)
        contrast = dt - nuisance @ coeff
        info = float(contrast @ contrast)
        if rank != 5 or info < .10 * (dt @ dt) or info <= 0.:
            return None
        weight = contrast / info
        # Linearization of the original XYZ, rate profile fit. Retain the
        # ordinary XYZ coordinates and account for their shared pixel noise.
        fit = np.linalg.solve(profile.T @ profile, profile.T)[:3]
    except np.linalg.LinAlgError:
        return None
    value = float(weight @ (raw.ravel() - hill - position[2]))
    variance = float(PIXEL_SD**2 * (weight @ weight) + RATE_FLOOR**2)
    cross = PIXEL_SD**2 * (fit @ weight)
    # The survey is a separate encounter. After it, allow a single unknown
    # plane shared by the warm visit and all the interlaced patches.
    plane = (np.vstack((fit, weight)) @ np.column_stack((x, y))) / 336.
    if not (np.isfinite(plane).all() and np.isfinite(cross).all()
            and np.isfinite(value) and np.isfinite(variance)):
        return None

    # Compress interpolation of the *actual* paid sample times to integer
    # knots. Apply the same contrast to thermal modes and every bend curve.
    left = np.floor(stamps).astype(int)
    fraction = stamps - left
    ticks = np.arange(left[0], left[-1] + 2)
    local = left - left[0]
    weights = (np.bincount(local, weight * (1. - fraction), minlength=len(ticks))
               + np.bincount(local + 1, weight * fraction, minlength=len(ticks)))
    if ticks[-1] >= visit.release:
        raise ValueError("Rate depends on unreleased time")
    return Rate(visit.center, visit.release, value, variance, cross, plane,
                ticks, weights)
