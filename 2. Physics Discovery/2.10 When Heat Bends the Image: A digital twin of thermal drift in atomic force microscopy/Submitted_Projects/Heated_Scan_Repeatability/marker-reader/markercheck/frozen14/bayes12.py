from functools import lru_cache

import numpy as np

from ..frozen import hybrid
from ..frozen.axis6 import AXIS
from ..frozen.camera import X, Y
from ..frozen.posterior import WIDE_CREEP
from ..frozen.process import interp
from ..frozen.slope import PIXEL_SD

_STEP = 4. / 961.

_ENCOUNTER = np.diag(np.array([1.5, 1.5, .20])**2)

_LEGACY = np.diag(np.array([1.8, 1.8, .215])**2)

_TILT = np.array([-.20, 0., .20])

_TILT_MASS = np.array([.45, .10, .45])

_TAU_AXIS = .04

_TAU_X = .20

@lru_cache(maxsize=1)
def _survey():
    """Linearize the common initial fit at its nominal centered geometry."""
    x, y = X.ravel(), Y.ravel()
    h = 8.*np.exp(-(x*x + y*y)/(2.*65.**2))
    dt = _STEP * (np.arange(len(x)) - (len(x)-1)/2.)
    profile = np.column_stack((-x*h/65.**2, -y*h/65.**2, np.ones(len(x)), dt))
    fit = np.linalg.solve(profile.T @ profile, profile.T)[:3]
    return _ENCOUNTER + PIXEL_SD**2 * (fit @ fit.T), fit @ (x/336.)

def _observations(bundle, t, positions, order, active, first):
    """Build joint Gaussian uncertainty and physical hypothesis loadings."""
    mu, F, (curves, logprior), old = bundle
    if old:
        raise ValueError("Expected the broad learned thermal bundle")
    n, p, q = len(t), 3*len(t), len(active)
    extra = []
    for i, r in active:
        for name in ('gradient', 'transverse'):
            feature = getattr(r, name, None)
            if feature is not None:
                extra.append((r, feature, name))
    dim = p+q+len(extra)
    y = np.empty(dim)
    J = np.empty((dim, F.shape[-1]))
    y[:p] = (positions - interp(mu, t)).ravel()
    J[:p] = interp(F, t).reshape(p, -1)
    axis = np.zeros(dim)
    cross = np.zeros(dim)
    survey_cov, survey_x = _survey()
    S = np.zeros((dim, dim))
    S[:p, :p] = np.tile(survey_cov, (n, n)) + np.kron(np.eye(n), _LEGACY)
    S[2:p:3, 2:p:3] += .21**2
    prior = hybrid._prior(logprior)
    D = np.empty((n+q+len(extra), *prior.shape))
    D[:n] = (interp(curves.T, t)[:, :, None]
             + order[:, None, None]*WIDE_CREEP)
    for j, (i, rate) in enumerate(active):
        if (abs(rate.center - t[i]) > 1.e-8 or rate.release > first
                or rate.ticks[0] < 0 or rate.ticks[-1] >= first):
            raise ValueError("Unreleased or misaligned rate")
        xyz = slice(3*i, 3*i+3)
        S[xyz, p+j] = S[p+j, xyz] = rate.xyz_cross
        pixel_cov = getattr(rate, 'xyz_pixel_cov', None)
        if pixel_cov is not None:
            # Replace only the independent patch term. Preserve the common
            # survey and offset contributions already in the diagonal block.
            S[xyz, xyz] += _ENCOUNTER + pixel_cov - _LEGACY
        # AXIS is the calibrated plane in marker XY coordinates. Its signed
        # amplitude is uncertain. A transverse X gradient may also be shared
        # by survey and subsequent visits. Keep both distinct.
        xy = getattr(rate, 'plane_xy', None)
        if xy is None and np.any(np.abs(rate.plane[:, 1]) > 1.e-9):
            xy = rate.plane
        if xy is not None:
            loading = xy @ AXIS
            cross[xyz] = xy[:3, 0] - survey_x
            cross[p+j] = xy[3, 0]
        else:
            loading = rate.plane[:, 0]
        axis[xyz], axis[p+j] = loading[:3], loading[3]
    channels = [(r, r, None) for _, r in active] + extra
    for j, (rate, feature, name) in enumerate(channels):
        row = p+j
        u, w = rate.ticks, feature.weights
        if name is not None:
            spatial = getattr(rate, name+'_xy', None)
            if spatial is not None:
                axis[row] = spatial @ AXIS
                cross[row] = spatial[0]
            else:
                axis[row] = float(name == 'gradient')
                cross[row] = float(name == 'transverse')
        y[row] = feature.value - w @ mu[u, 2]
        J[row] = w @ F[u, 2]
        S[row, row] = feature.variance
        D[n+j] = (curves[:, u] @ w)[:, None]
    S += (J @ J.T + _TAU_AXIS**2 * np.outer(axis, axis)
          + _TAU_X**2 * np.outer(cross, cross))
    selector = np.r_[np.arange(2, p, 3), np.arange(p, dim)]
    E = np.column_stack((np.eye(dim)[:, selector], axis))
    offsets = np.vstack((np.repeat(D.reshape(len(D), -1), len(_TILT), axis=1),
                         np.tile(_TILT, prior.size)))
    lp = (prior[:, :, None] + np.log(_TILT_MASS)).ravel()
    return y, S, E, offsets, lp
