"""Numerical excerpts from Study 12B axis6.py. See sources.json."""

from dataclasses import replace
import numpy as np
from .slope import PLANE_EDGE_SD

AXIS = (15./480.5, 465./480.5)

AMPLITUDE = .20  # nm, coefficient of the calibrated spatial profile

def correct(xyz, rate, amplitude=0., residual_sd=AMPLITUDE):
    """Return adjusted XYZ and Rate for a common plane along the fixed axis.

    Defaults integrate A ~ N(0, .20^2) in the Study 05 hybrid likelihood.
    Pass raw fits at every prefix. Never feed the transformed result back in.
    With no rate the original XYZ is retained, since no loading is supplied.
    """
    if not (np.isfinite(amplitude) and np.isfinite(residual_sd) and residual_sd >= 0.):
        raise ValueError("Expected a finite amplitude and nonnegative residual SD")
    if rate is None:
        return xyz, None
    loc = np.asarray(xyz, float)
    sensitivity = np.asarray(rate.plane, float)
    if (loc.shape != (3,) or sensitivity.shape != (4,2)
            or not np.isfinite(loc).all() or not np.isfinite(sensitivity).all()):
        raise ValueError("Expected one valid unadjusted XYZ and Rate")
    axis = sensitivity @ AXIS
    # The existing engine inserts PLANE_EDGE_SD^2 * P P.T across all visits.
    # A single nonzero column gives exactly the desired rank-one covariance.
    loading = np.zeros((4, 2))
    loading[:, 0] = axis * (residual_sd / PLANE_EDGE_SD)
    adjusted = replace(rate, value=float(rate.value - amplitude*axis[3]), plane=loading)
    return loc - amplitude*axis[:3], adjusted
