"""Two-reading empirical restart scores, in nm. Lower favors restarting.

All three use the last (NE) column and its cold baseline. Model inputs are
the public nominal setup and the completed piecewise-linear command. There
is no fitted cutoff, realized apparatus parameter or future reading here.
"""
from functools import lru_cache

import numpy as np


SCORES = ('decay30', 'decay60', 'decay_history')
START = 96. + .525/128.    # seconds after restart to the first raster exposure
NE_LAG = 3.3               # seconds, sampled once per second
SCALES = (.95, 1., 1.05)
_DEFER = np.finfo(float).max


def _slow_gain(rate, spatial):
    """Asymptotic lagged-probe to first-pixel displacement conversion."""
    return (spatial * np.exp(-START*rate) * (-np.expm1(rate - 1./NE_LAG))
            / (-np.expm1(-1./NE_LAG)))


@lru_cache(maxsize=3)
def _basis(rates, horizon):
    """Public decay and 1 Hz sensor impulse responses. No case data cached."""
    beta = np.asarray(SCALES)[:, None] * np.asarray(rates)[None, :]
    # Ramp quadrature for one unit interval, split at its two endpoints.
    h = -np.expm1(-beta)/beta
    right = (1. - h)/beta
    old, new = h - right, right
    time = np.arange(horizon, dtype=float)[None, :, None]
    E = np.exp(-beta[:, None, :]*time)
    # L_n=(1-a) sum_{i=0}^n a^(n-i) exp(-beta*i), a=exp(-1/tau).
    # Use the equal-pole limit to avoid a nearly singular subtraction.
    delta = np.abs(beta[:, None, :] - 1./NE_LAG)
    den = -np.expm1(-delta)
    series = np.divide(-np.expm1(-(time+1.)*delta), den,
                       out=np.broadcast_to(time+1., E.shape).copy(), where=den > 0.)
    L = (-np.expm1(-1./NE_LAG) * series *
         np.exp(-np.minimum(beta[:, None, :], 1./NE_LAG)*time))
    return old, new, E, L, np.exp(-START*beta)


def _nominal(m, knots, length):
    """Three deterministic public predictions versus elapsed ambient time."""
    p = np.asarray(knots, dtype=float)
    if (p.ndim != 2 or p.shape[1] != 2 or not len(p) or not np.isfinite(p).all()
            or p[0, 0] != 0. or p[-1, 1] != 0. or np.any(p[:, 1] < 0.)
            or np.any(np.diff(p[:, 0]) <= 0.) or np.any(p[:, 0] != np.floor(p[:, 0]))):
        raise ValueError('Expected a completed nonnegative command with integer-second knots')
    duration = int(p[-1, 0])
    old, new, E, L, lead = _basis(tuple(m['r']), max(1801, length, duration))
    u = np.interp(np.arange(duration+1), p[:, 0], p[:, 1])
    endpoints = np.stack((u[:-1][::-1], u[1:][::-1]))
    drive = np.asarray(SCALES)[:, None]*m['b']
    node = m['U'][m['ids'][-1]]

    def terminal(kernel):
        both = endpoints @ kernel[:, :duration]
        return drive*(old*both[:, 0] + new*both[:, 1])

    coefficients = terminal(E)
    # Do not reset the thermometer state on entering ambient. In addition
    # to the filtered response of the terminal thermal state, propagate
    # the pre-terminal filter memory exactly once.
    lag_at_zero = terminal(L) @ node
    sensed = coefficients * node
    memory = lag_at_zero - (-np.expm1(-1./NE_LAG)) * sensed.sum(1)
    predicted = (L[:, :length] @ sensed[:, :, None]).squeeze(-1)
    predicted += memory[:, None] * np.exp(-np.arange(length)/NE_LAG)
    mechanics = m['U'].T @ m['n'].P
    xyz = E[:, :length] @ ((lead*coefficients)[:, :, None] * mechanics)
    return predicted, np.linalg.norm(xyz, axis=-1)


def _pair(y, elapsed, lookback):
    earlier = np.maximum(0, elapsed-lookback)
    span = elapsed-earlier
    valid = (span > 0) & (y > 0.) & (y[earlier] > 0.)
    logy = np.log(y, out=np.zeros_like(y), where=y > 0.)
    drop = np.divide(logy[earlier]-logy, span, out=np.zeros_like(y), where=valid)
    return earlier, span, valid, drop


def _history_gain(predicted, displacement, pair, fallback):
    """Invert a two-point log drop, then interpolate model displacement gain."""
    earlier, span, valid, drop = pair
    good = predicted > 0.
    ratio = np.divide(displacement, predicted, out=fallback.copy(), where=good)
    logp = np.log(predicted, out=np.zeros_like(predicted), where=good)
    change = (logp[:, earlier]-logp) / np.maximum(span, 1)
    lower, upper = np.diff(change, axis=0)
    # A flat, nonmonotone, or unsupported two-point inverse cannot estimate
    # the clock. Use the nominal command-based gain on those ticks.
    monotone = (((lower > 1.e-10) & (upper > 1.e-10))
                | ((lower < -1.e-10) & (upper < -1.e-10)))
    usable = valid & np.all(good & good[:, earlier], axis=0) & monotone
    direction = drop - change[1]
    high = direction*upper >= 0.
    increment = np.abs(np.where(high, upper, lower))
    amount = np.divide(np.abs(direction), increment,
                       out=np.zeros_like(drop), where=usable)
    neighbor = np.where(high, ratio[2], ratio[0])
    return ratio[1] + np.minimum(1., amount)*(neighbor-ratio[1])


def predict(m, knots, readings, baseline):
    """Return one vector per score for all supplied post-command ticks.

    readings[t] is simultaneous SW, SE, NW, NE at second t. A single NE
    vector also works. baseline is the corresponding cold reading. The
    public setup dictionary has the format of rescan15.setup(). At tick t
    the only measured inputs are the baseline, y[t], y[max(0,t-L)].
    """
    observed = np.asarray(readings, dtype=float)
    if observed.ndim == 2:
        observed = observed[:, -1]
    if observed.ndim != 1 or not len(observed):
        raise ValueError('Expected a nonempty NE vector or a tick-by-channel matrix')
    corrected = observed - np.asarray(baseline, dtype=float).ravel()[-1]
    # Permit roundoff at equilibrium. Otherwise a negative or nonfinite
    # current reading defers this tick without affecting earlier scores.
    available = np.isfinite(corrected) & (corrected >= -1.e-9)
    y = np.where(available, np.maximum(corrected, 0.), 0.)
    elapsed = np.arange(len(y))
    lam = float(m['r'][0])
    mode = m['U'][:, 0]
    sensitivity = abs(mode[m['ids'][-1]])
    if not 0. < lam*SCALES[-1] < 1./NE_LAG or sensitivity <= 0.:
        raise ValueError('Expected a visible slow pole below the NE lag pole')
    spatial = np.linalg.norm(mode @ m['n'].P) / sensitivity
    out = {}
    for seconds in (30, 60):
        pair = _pair(y, elapsed, seconds)
        rate = np.where(pair[2], np.clip(pair[3], lam*SCALES[0], lam*SCALES[-1]), lam)
        out['decay'+str(seconds)] = np.where(available, y*_slow_gain(rate, spatial), _DEFER)
    # 'pair' is the 60-second pair. The history variant consumes no other
    # thermometer readings. Its model uses all public command knots.
    temp, norm = _nominal(m, knots, len(y))
    fallback = np.broadcast_to(_slow_gain(lam*np.asarray(SCALES), spatial)[:, None],
                               temp.shape)
    gain = _history_gain(temp, norm, pair, fallback)
    out['decay_history'] = np.where(available, y*gain, _DEFER)
    return out
