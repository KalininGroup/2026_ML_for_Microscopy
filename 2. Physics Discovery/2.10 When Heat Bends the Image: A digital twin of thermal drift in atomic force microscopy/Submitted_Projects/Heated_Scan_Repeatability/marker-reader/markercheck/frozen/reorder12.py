"""A marker readout for arbitrary permutations of a paid 31×31 visit.

The existing Study 11 modules must be on the import path. This module
does not alter a Visit, reference fit, sample array or acquisition record.
Sample j is always (visit.pixels[j], ids[j], raw[j]). See README.md for
the noise and spatial-axis conventions and the separate projected control.
"""
from dataclasses import dataclass
import math

import numpy as np

from . import axis6
from .camera import X, Y
from . import readout6
from . import slip10
from .slope import PIXEL_SD


@dataclass(frozen=True)
class Reading(slip10.Reading):
    """Compatibility fields first, followed by the uncollapsed spatial terms."""
    plane_xy: np.ndarray
    xyz_pixel_cov: np.ndarray
    gradient_xy: np.ndarray | None
    transverse: slip10.Gradient | None
    transverse_xy: np.ndarray | None


@dataclass(frozen=True)
class _View:
    """Expose paid locations to readout6 without pre-sorting the clock or heights."""
    rows: tuple
    pixels: np.ndarray
    center: float
    release: int
    flat: np.ndarray


def _prepare(visit, raw, ids):
    rows = np.asarray(tuple(visit.rows))
    if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not 1 <= len(rows) <= 31
            or rows.min() < 0 or rows.max() > 30):
        raise ValueError("Expected global integer marker row IDs in 0..30.")
    ordered = tuple(sorted(int(x) for x in rows))
    if len(set(ordered)) != len(ordered):
        raise ValueError("Repeated visit rows.")
    n = len(ordered)*31
    addresses = np.asarray(ids)
    values = np.asarray(raw, dtype=float)
    if (addresses.shape != (n,) or addresses.dtype.kind not in "iu"
            or addresses.min() < 0 or addresses.max() >= 961 or values.shape != (n,)):
        raise ValueError("Expected one global integer address and chronological height per paid pixel.")
    # readout6._patch verifies the exact permutation of the paid raster,
    # strictly increasing timestamps, the center and the final available tick.
    stamps = np.asarray(visit.pixels, dtype=float)
    center, release = float(visit.center), float(visit.release)
    if not (math.isfinite(center) and math.isfinite(release) and release.is_integer()):
        raise ValueError("Expected finite center and integer release.")
    view = _View(ordered, stamps, center, int(release), addresses.astype(np.intp, copy=False))
    return view, values


def _gradient(target, nuisance, residual, plane, stamps, ticks, min_rank):
    """Contrast target against nuisance columns and restore the actual time knots."""
    coef, _, rank, _ = np.linalg.lstsq(nuisance, target, rcond=None)
    contrast = target - nuisance @ coef
    info = float(contrast @ contrast)
    if rank < min_rank or not np.isfinite(info) or info < PIXEL_SD**2:
        return None, None
    w = contrast/info
    if max(float(np.max(abs(w @ nuisance))), abs(w @ target-1.)) > 1.e-7:
        return None, None
    # Same white-pixel variance, linearization floor and signed time response
    # as slip10._gradient. No assumed plane amplitude enters this contrast.
    value = float(w @ residual)
    left = np.floor(stamps).astype(int)
    frac = stamps-left
    start = left-ticks[0]
    size = len(ticks)
    if start[0] < 0 or start[-1]+1 >= size:
        raise ValueError("Gradient and rate readout clocks disagree.")
    weights = (np.bincount(start, w*(1.-frac), minlength=size)
               + np.bincount(start+1, w*frac, minlength=size))
    return slip10.Gradient(value, PIXEL_SD**2/info+.025**2, weights), w @ plane


def _extra(view, z, pos, rate, attach_gradients):
    x, y = X.ravel()[view.flat], Y.ravel()[view.flat]
    dt = view.pixels-view.center
    hill, fit, nuisance, plane = readout6._linearize(pos, x, y, dt)
    xyz_cov = PIXEL_SD**2*(fit @ fit.T)
    if not attach_gradients:
        return xyz_cov, None, None, None, None
    # Match slip10's original projection column order to retain numerical parity.
    # readout6 nuisance columns are [1, gx, gy, dt gx, dt gy].
    common = np.column_stack((nuisance[:, 0], dt, nuisance[:, 1:]))
    axis = (axis6.AXIS[0]*x+axis6.AXIS[1]*y)/336.
    residual = z-hill-pos[2]
    grade, grade_xy = _gradient(axis, common, residual, plane, view.pixels, rate.ticks, 6)
    # An independent transverse reading measures x/336 after removing the
    # fixed calibrated axis, the XYZ profile, speed and lateral-motion terms.
    # On a full forward raster the calibrated axis lies in span{1, dt}.
    # Its extra column is then redundant but the X contrast can still exist.
    try:
        cross, cross_xy = _gradient(plane[:, 0], np.column_stack((common, axis)),
                                    residual, plane, view.pixels, rate.ticks, 6)
    except np.linalg.LinAlgError:
        cross, cross_xy = None, None
    return xyz_cov, grade, grade_xy, cross, cross_xy


def _read(visit, raw, survey_fit, ids, projected):
    view, z = _prepare(visit, raw, ids)
    pos, rate = readout6.read(view, z, method="strict" if projected else "standard")
    if pos is None or survey_fit is None:
        return None, None
    survey = np.asarray(survey_fit, dtype=float)
    if survey.shape != (3,):
        raise ValueError("The absolute survey fit must be a length-three XYZ vector in nm.")
    if not np.isfinite(survey).all():
        return None, None
    relative, adjusted = axis6.correct(pos-survey, rate)
    if adjusted is None:
        return relative, None
    try:
        cov, grade, grade_xy, cross, cross_xy = _extra(view, z, pos, rate, not projected)
    except np.linalg.LinAlgError:
        # An unreliable profile inverse cannot support a noise correlation claim.
        return relative, None
    return relative, Reading(
        center=adjusted.center, release=adjusted.release, value=adjusted.value,
        variance=adjusted.variance, xyz_cross=adjusted.xyz_cross, plane=adjusted.plane,
        ticks=adjusted.ticks, weights=adjusted.weights, gradient=grade,
        plane_xy=rate.plane.copy(), xyz_pixel_cov=cov, gradient_xy=grade_xy,
        transverse=cross, transverse_xy=cross_xy,
    )


def read(visit, raw, survey_fit, ids):
    """Return survey-relative XYZ and the ordinary calibrated rate with optional contrasts.

    Forward input matches slip10.read. For other permutations, both the
    profile and each contrast use the actual chronological sample locations.
    Pass the survey once. No second subtraction or axis correction is needed.
    """
    return _read(visit, raw, survey_fit, ids, projected=False)


def read_projected(visit, raw, survey_fit, ids):
    """Profile residual rate with both spatial plane slopes projected out.

    Keep the same XYZ fit. Withhold the rate if the original 10% retained-time
    information criterion fails. No ordinary fallback and no extra gradients,
    since a projected rate may share pixel noise with those gradients.
    """
    return _read(visit, raw, survey_fit, ids, projected=True)
