"""Current-visit thermal consistency and lag-aware controls.

The caller supplies only the paid observation prefix and a temperature-
conditioned learned bundle. Nothing here fits thresholds, accesses the
thermal generator, selects a case family or requests another observation.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.signal import lfilter
from scipy.special import expit, ndtr

from ..frozen import axis6
from . import bayes12
from ..frozen import readout6
from ..frozen.camera import X, Y
from ..frozen.slope import PIXEL_SD


SCORES = ('fusion', 'tail', 'lag_adjusted', 'fusion_white')
_CARRY = .06
_DIRECTION = .02
_AR = .70
_INNOVATION = .045
_MAX_LOG_ODDS = 6.


@dataclass(frozen=True)
class Noise:
    """Readout diagnostics for one encounter, ordered XYZ, rate, axis, X."""
    center: float
    release: int
    count: int
    log_odds: float
    bias: np.ndarray
    delta_cov: np.ndarray


@lru_cache(maxsize=32)
def _factor(count):
    """Banded covariance of the lagged noise after one AR difference."""
    # W maps z[j] to z[j]-rho*z[j-1]. H carries the preceding pixel into
    # this reading with the first pixel unchanged. W H has three diagonals.
    a = np.full(count, 1. - _CARRY)
    a[0] = 1.
    b = np.zeros(count)
    b[1:] = _CARRY - _AR*a[:-1]
    c = np.zeros(count)
    c[2:] = -_AR*_CARRY
    band = np.zeros((3, count))
    band[0] = PIXEL_SD**2*(a*a + b*b + c*c) + _INNOVATION**2
    band[1, :-1] = PIXEL_SD**2*(b[1:]*a[:-1] + c[1:]*b[:-1])
    band[2, :-2] = PIXEL_SD**2 * c[2:]*a[:-2]
    chol = cholesky_banded(band, lower=True, check_finite=False)
    return chol, float(2.*np.log(chol[0]).sum())


def _lag_evidence(residual, bias, basis):
    """Restricted likelihood on the complement of the fitted marker."""
    n, rank = basis.shape
    white = residual - basis @ (basis.T @ residual)
    norm0 = white @ white / PIXEL_SD**2
    logdet0 = (n-rank)*np.log(PIXEL_SD**2)
    # W has determinant 1. Integrating common unknown nuisance coefficients
    # adds log det(B' C^-1 B) to the noise log determinant.
    values = np.column_stack((white-bias, basis))
    values[1:] -= _AR * values[:-1]
    factor, logdet1 = _factor(n)
    gram = values.T @ cho_solve_banded((factor, True), values, check_finite=False)
    nuisance = gram[1:, 1:]
    sign, penalty = np.linalg.slogdet(nuisance)
    if sign <= 0:
        raise ValueError("Invalid restricted covariance")
    norm1 = gram[0, 0] - gram[0, 1:] @ np.linalg.solve(nuisance, gram[1:, 0])
    return .5 * float(norm0 + logdet0 - norm1 - logdet1 - penalty)


def _transfer(gain):
    """Extra covariance of the chronological linearized readouts."""
    # Multiply the influence rows by H and W^-1 without a pixel-square matrix.
    carried = gain.copy()
    carried[:, 1:] -= _CARRY*gain[:, 1:]
    carried[:, :-1] += _CARRY*gain[:, 1:]
    correlated = lfilter([1.], [1., -_AR], gain[:, ::-1], axis=1)
    return (PIXEL_SD**2*(carried @ carried.T - gain @ gain.T)
            + _INNOVATION**2*(correlated @ correlated.T))


def read(v, raw, ids, absolute_xyz):
    """Extract the lag diagnostic after an accepted ordinary reorder12 fit.

    Keep raw and ids chronological. Pass survey_fit + relative_xyz.
    No unobserved pixel or future thermometer value is accessed.
    """
    z = np.asarray(raw, float).ravel()
    addresses = np.asarray(ids)
    pos = np.asarray(absolute_xyz, float)
    t = np.asarray(v.pixels, float)
    if (addresses.dtype.kind not in 'iu' or addresses.shape != t.shape
            or z.shape != t.shape or pos.shape != (3,) or len(z) < 10
            or not np.isfinite(z).all() or not np.isfinite(pos).all()
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or t[-1] >= v.release):
        raise ValueError("Malformed marker reading")
    expected = (np.asarray(v.rows)[:, None]*31 + np.arange(31)).ravel()
    if not np.array_equal(np.sort(addresses), np.sort(expected)):
        raise ValueError("Chronological addresses differ from the paid mask")
    x, y = X.ravel()[addresses], Y.ravel()[addresses]
    dt = t - v.center
    hill, profile, nuisance, plane = readout6._linearize(pos, x, y, dt)
    # Preserve the ordinary profile influence. The nuisance columns include
    # constant height, both shifts and both first-order lateral velocities.
    Q, R = np.linalg.qr(np.column_stack((nuisance, dt)), mode='reduced')
    if np.min(np.abs(np.diag(R))) < 1.e-10:
        raise ValueError("Singular local marker geometry")
    gain = np.zeros((6, len(z)))
    gain[:3] = profile
    gain[3] = Q[:, -1] / R[-1, -1]
    for j, target in enumerate((plane @ axis6.AXIS, plane[:, 0]), 4):
        contrast = target - Q @ (Q.T @ target)
        info = float(contrast @ contrast)
        if info >= PIXEL_SD**2:
            gain[j] = contrast / info
        # Even a weak spatial cue is a nuisance in readout-noise estimation.
        if info > 1.e-12:
            Q = np.column_stack((Q, contrast / np.sqrt(info)))
    bias = np.zeros_like(z)
    bias[1:] = (-_CARRY*np.diff(hill) + _DIRECTION*np.sign(np.diff(x)))
    log_odds = _lag_evidence(z-hill, bias, Q)
    return Noise(float(v.center), int(v.release), len(z), log_odds,
                 gain @ bias, _transfer(gain))


def _adjust(y, cov, centers, first, rates, noise, order, counts):
    """Propagate readout uncertainty without counting the nominal noise twice."""
    n = len(centers)
    if len(noise) != n:
        raise ValueError("Missing chronological lag diagnostic")
    need = len(y)
    means = np.zeros(need)
    delta = np.zeros_like(cov)
    extra = 4*n
    total = 0.
    for i, (obs, r) in enumerate(zip(noise, rates)):
        if (abs(centers[i] - obs.center) > 1.e-8 or obs.release > first
                or obs.release != r.release or not np.isfinite(obs.log_odds)
                or (counts is not None and counts[order[i]] != obs.count)):
            raise ValueError("Mismatched or unreleased lag diagnostic")
        total += min(_MAX_LOG_ODDS, max(-_MAX_LOG_ODDS, obs.log_odds))
        rows = [3*i, 3*i+1, 3*i+2, 3*n+i]
        keep = [0, 1, 2, 3]
        for k, attr in enumerate(('gradient', 'transverse'), 4):
            if getattr(r, attr, None) is not None:
                rows.append(extra)
                keep.append(k)
                extra += 1
        means[rows] = obs.bias[keep]
        delta[np.ix_(rows, rows)] = obs.delta_cov[np.ix_(keep, keep)]
    if extra != need:
        raise ValueError("Readout channel layout changed")
    # Equal prior odds, one shared detector state across the released prefix.
    # Propagate the between-state uncertainty as well as the expected covariance.
    p = float(expit(total))
    out = cov + p*delta + p*(1.-p)*np.outer(means, means)
    return y - p*means, out, p


def _thermal(y, S, E, D, lp, row):
    """Score one held-out rate while leaving its detector-time sample paid."""
    unit = np.zeros(len(y))
    unit[row] = 1.
    sol = np.linalg.solve(S, np.column_stack((y, E, unit)))
    precision = sol[row, -1]
    if precision <= 0. or not np.isfinite(precision):
        raise ValueError("Invalid conditional precision")
    z = (sol[row, 0] - sol[row, 1:-1] @ D) / np.sqrt(precision)
    # Remove precisely this rate's likelihood. Sign and delay support now
    # depends on positions, other rates and spatial contrasts, not this z.
    proj = E.T @ sol[:, :-1]
    joint = lp + proj[:, 0] @ D - .5*np.sum(D * (proj[:, 1:] @ D), axis=0)
    held = joint + .5*z*z
    mass = np.exp(held - held.max())
    tail = 2.*min(float(mass @ ndtr(z)), float(mass @ ndtr(-z))) / mass.sum()
    ordinary = -np.log(max(1.e-300, min(1., tail)))
    # The public bank is ordered by start time, response pole, signed
    # magnitude, visit creep, then marker-plane center. Profile over the
    # ten onset/sign groups. Retain the conditional nuisance law in each.
    def group(x):
        return x.reshape(5, 5, 2, 2, 5, 3).sum(axis=(1, 3, 4, 5))
    prior = group(np.exp(lp))
    def strongest(log_weights):
        peak = log_weights.max()
        return peak + np.log(np.max(group(np.exp(log_weights-peak)) / prior))
    profile = max(0., float(strongest(held) - strongest(joint)))
    return profile, float(ordinary)


def _simple(y, S, E, index, current_rate):
    """Current rate after accounting for this patch's measured spatial gradients."""
    count = sum(getattr(current_rate, name, None) is not None
                for name in ('gradient', 'transverse'))
    ix = np.r_[index, np.arange(len(y)-count, len(y))]
    # Moment match the signed tilt and keep the smooth thermal covariance.
    tilt_var = float(bayes12._TILT_MASS @ bayes12._TILT**2)
    A = S[np.ix_(ix, ix)] + tilt_var*np.outer(E[ix, -1], E[ix, -1])
    inv = np.linalg.solve(A, np.eye(len(ix))[:, 0])
    return abs(float(inv @ y[ix])) / np.sqrt(inv[0])


def scores(bundle, centers, positions, now, ordinal, rates, noise, *,
           visit_samples=None, report=None):
    """Return current-look scores. Higher means more evidence for a check.

    Calibrate on the maximum over eligible releases. A failed ordinary
    read must be charged by the caller, just as in detect12.score.
    """
    t = np.asarray(centers, float)
    xyz = np.asarray(positions, float)
    order = np.asarray(ordinal)
    ticks = np.atleast_1d(now)
    n = len(t)
    if (n < 1 or len(rates) != n or len(order) != n or order.dtype.kind not in 'iu'
            or xyz.shape != (n, 3) or not np.isfinite(xyz).all()
            or not np.isfinite(t).all() or np.any(np.diff(t) <= 0)
            or not len(ticks) or not np.isfinite(ticks).all() or np.ceil(t[-1]) >= ticks[0]
            or np.any(order[1:] <= order[:-1]) or order[0] < 0
            or (visit_samples is not None and order[-1] >= len(visit_samples))
            or any(r is None for r in rates)):
        raise ValueError("Expected successful chronological marker fits")
    active = list(enumerate(rates))
    y, S, E, D, lp = bayes12._observations(bundle, t, xyz, order, active, ticks[0])
    p = 4*n-1
    white, _ = _thermal(y, S, E, D, lp, p)
    adjusted, C, lag = _adjust(y, S, t, ticks[0], rates, noise, order, visit_samples)
    full, tail = _thermal(adjusted, C, E, D, lp, p)
    simple = _simple(adjusted, C, E, p, rates[-1])
    if report is not None:
        report.update(lag_weight=lag, current_rate_bias_nm_s=float(y[p]-adjusted[p]),
                      current_rate_variance_change=float(C[p, p]-S[p, p]))
    out = (full, tail, float(simple), white)
    if not np.isfinite(out).all():
        raise FloatingPointError("Invalid marker consistency score")
    return dict(zip(SCORES, out))
