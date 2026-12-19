"""Prefix-only marker-motion likelihoods for a supplied, public visit schedule.

score(..., mode='onset') is a natural log Bayes factor. 'innovation' is a
Gaussian conditional residual energy, not a Bayes factor. Both increase
with evidence against a stationary reference. No RNG or assessment I/O.
"""
from functools import lru_cache

import numpy as np

from . import hybrid
from .axis6 import AXIS
from .camera import X, Y
from .posterior import WIDE_CREEP
from .process import interp
from .slope import PIXEL_SD


_DEFAULT = (961, 248, 248, 248, 217)
_STEP = 4. / 961.
_SPEED = .11
_SPEED_SD = .04
_INDEPENDENT_SD = .12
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


@lru_cache(maxsize=256)
def _templates(samples, accepted, rates):
    """Unit velocity responses. No unobserved readings are used in planning.

    A shared normal amplitude centered at either sign of _SPEED is marginalized
    for each of four response patterns. A fifth model has independent Gaussian
    velocities from onset. Templates coincide if future observations are absent.
    """
    count = len(samples) - 1
    starts = np.empty(count+1)
    starts[0] = .05
    starts[1] = .95 if count == 1 else .55
    if count > 1:
        starts[2:] = .40/(count-1)
    levels, active = np.asarray(accepted, int), np.asarray(rates, int)
    times = (np.asarray(samples)-1) * _STEP
    schedule = np.arange(len(samples))
    widths = len(accepted) + len(rates)
    records = {}
    independent = np.zeros(len(rates)+1)
    for k, chance in enumerate(starts):
        # All states before this onset are exactly the clean model.
        affected = active >= k
        recurring = affected.astype(float)
        alternating = recurring * np.where((active-k) % 2, -1., 1.)
        single = (active == k).astype(float)
        span = times * (schedule >= k)
        # During an affected visit the accumulated motion at its center is
        # the completed sample spans plus half the current sample span.
        retained = (np.cumsum(span) - .5*span)[levels]
        for mass, velocity, z in ((.28, recurring, None), (.28, alternating, None),
                                  (.14, single, None), (.15, recurring, retained)):
            d = np.zeros(widths)
            d[len(accepted):] = velocity
            if z is not None:
                d[:len(accepted)] = z
            key = tuple(d)
            records[key] = records.get(key, 0.) + chance*mass
        independent[int(affected.sum())] += .15*chance
    return (np.asarray(list(records)), np.log(np.asarray(list(records.values()))),
            independent)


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


def _logsum(values):
    peak = np.max(values)
    return float(peak + np.log(np.sum(np.exp(values-peak))))


def _onset(y, S, E, offsets, lp, n, q, templates):
    """Integrate the alternatives relative to the exact null posterior."""
    solved = np.linalg.solve(S, np.column_stack((y, E)))
    projection = E.T @ solved
    K = projection[:, 1:]
    b = projection[:, :1] - K @ offsets
    # The reference density includes tilt and the thermal shock/creep bank.
    # Normalize once. All alternative comparisons use this same reference.
    weights = lp + .5*np.sum(offsets*(projection[:, :1]+b), axis=0)
    weights -= _logsum(weights)
    b = b[:n+q]
    K = K[:n+q, :n+q]
    patterns, logmass, independent = templates
    u = patterns @ b
    precision = np.sum((patterns @ K)*patterns, axis=1)[:, None]
    denominator = 1. + _SPEED_SD**2 * precision
    center = ((.5*_SPEED_SD**2*u*u - .5*_SPEED**2*precision) / denominator
              - .5*np.log(denominator) + weights + logmass[:, None])
    opposite = _SPEED*u / denominator
    # Equal sign mass. Subtract the common peak before exponentiating.
    peak = np.max(center + np.abs(opposite))
    shared = peak + np.log(.5*(np.exp(center+opposite-peak).sum()
                                + np.exp(center-opposite-peak).sum()))
    # For independent velocities, reverse chronology factors every suffix
    # with the corresponding leading principal block of one Cholesky factor.
    if independent[0] > 0.:
        shared = np.logaddexp(shared, np.log(independent[0]))
    if q:
        kr = K[n:, n:][::-1, ::-1]
        L = np.linalg.cholesky(np.eye(q) + _INDEPENDENT_SD**2 * kr)
        whiten = np.linalg.solve(L, _INDEPENDENT_SD*b[n:][::-1])
        evidence = np.cumsum(.5*whiten**2 - np.log(np.diag(L))[:, None], axis=0)
        for i, chance in enumerate(independent[1:]):
            if chance > 0.:
                shared = np.logaddexp(shared, np.log(chance) + _logsum(weights + evidence[i]))
    return float(shared)


def _innovation(y, S, E, offsets, lp, rows):
    """Quadratic energy of the observed in-scan rates given all other channels."""
    mass = np.exp(lp)
    offset = offsets @ mass
    centered = offsets - offset[:, None]
    matched = S + E @ ((centered * mass) @ centered.T) @ E.T
    rhs = np.column_stack((y - E @ offset, np.eye(len(y))[:, rows]))
    projection = np.linalg.solve(matched, rhs)[rows]
    delta = projection[:, 0]
    return float(delta @ np.linalg.solve(projection[:, 1:], delta))


def score(bundle, centers, positions, now, ordinal, slopes, mode='onset', *,
          visit_samples=None):
    """Return one finite scalar at the current release. See README for units.

    visit_samples is the public schedule's sample counts including the warm
    visit, irrespective of missing fits. No readings outside this prefix enter.
    """
    if mode not in ('onset', 'innovation'):
        raise ValueError("Unknown evidence mode")
    samples = tuple(_DEFAULT if visit_samples is None else visit_samples)
    t = np.asarray(centers, float)
    pos = np.asarray(positions, float)
    order = np.asarray(ordinal)
    ticks = np.atleast_1d(now)
    n = len(t)
    if (len(samples) < 2 or min(samples) < 2 or not len(ticks) or
            ticks.ndim != 1 or not np.isfinite(ticks).all() or
            t.shape != (n,) or order.shape != (n,) or len(slopes) != n or
            len(pos) != n or np.any(np.diff(ticks) <= 0)):
        raise ValueError("Malformed observation prefix")
    if not n:
        return 0.
    if (not np.isfinite(t).all() or np.ceil(t[-1]) >= ticks[0] or
            np.any(np.diff(t) <= 0) or order.dtype.kind not in 'iu' or
            np.any(order[1:] <= order[:-1]) or order[0] < 0 or order[-1] >= len(samples)
            or pos.shape != (n, 3) or not np.isfinite(pos).all()):
        raise ValueError("Need finite released XYZ observations in original visit order")
    active = [(i, r) for i, r in enumerate(slopes) if r is not None]
    if not active:
        return 0.
    rates = tuple(int(order[i]) for i, _ in active)
    obs = _observations(bundle, t, pos, order, active, ticks[0])
    if mode == 'innovation':
        rows = np.array([3*n+j for j, o in enumerate(rates) if o > 0], dtype=int)
        value = _innovation(*obs, rows) if len(rows) else 0.
    else:
        plans = _templates(samples, tuple(map(int, order)), rates)
        value = _onset(*obs, n, len(rates), plans)
    if not np.isfinite(value):
        raise ValueError("Nonfinite marker evidence")
    return value
