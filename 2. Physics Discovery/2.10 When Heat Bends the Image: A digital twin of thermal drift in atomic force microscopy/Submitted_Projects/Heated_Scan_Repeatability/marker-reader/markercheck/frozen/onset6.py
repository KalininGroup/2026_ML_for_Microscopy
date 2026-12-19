"""Numerical excerpts from Study 12B onset6.py. See sources.json."""

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import logsumexp

_T = 268

_WIDTH = 4

def condition(bundle, sensor_prefix, event, cal, report=None, *, mode='joint'):
    """Condition once at a release, before any marker likelihood is applied.

    Only the first rank columns of F are learned residuals. The inherited
    physical uncertainty and the causal mean-temperature path are untouched.
    The five timing bins have identical sensor likelihoods for either sign.
    """
    if mode not in ('thermal', 'timing', 'joint') or event != cal['o6_event'].item():
        raise ValueError("Unexpected conditioning mode or event calibration")
    mu, factors, (curves, logp), old = bundle
    if old or logp.shape != (100, 5):
        raise ValueError("Condition the original learned state before replacing priors")
    y = np.asarray(sensor_prefix, dtype=float)
    if y.ndim != 2 or y.shape[1] != 4 or not 1 <= len(y) <= _T or not np.isfinite(y).all():
        raise ValueError("Expected a finite, released four-channel prefix")
    k = (len(y)-1) // _WIDTH
    d = k * 4
    if not k:
        return bundle
    observed = y[1:1+k*_WIDTH].reshape(k, _WIDTH, 4).mean(1) - y[0]
    white = solve_triangular(cal['o6_lower'][:d, :d],
                             observed.ravel() - cal['o6_center'][:d], lower=True)
    # Limit the influence of unexpected histories. The multiplier tends to
    # zero as the entire profile leaves the calibrated region.
    energy = float(white @ white)
    trust = min(1., np.sqrt((d + 3.*np.sqrt(2.*d)) / max(energy, 1.)))
    w = np.clip(white, -4., 4.)
    templates = cal['o6_signals'][:d]
    ll = trust * (w @ templates - .5 * np.sum(templates**2, axis=0))
    if mode != 'thermal':
        logp = logp + np.repeat(ll, 20)[:, None]
        logp -= logsumexp(logp)
    timing = np.exp(logp).reshape(5, -1).sum(1)
    if mode != 'timing':
        cross = cal['o6_cross'][:d] * (trust * cal['o6_strength'][k])
        rank = cross.shape[1]
        # Marginalize the small residual uncertainty in the thermometer
        # template. Match its first two moments before the marker likelihood.
        offsets = cross.T @ templates
        mean_offset = offsets @ timing
        delta = w @ cross - mean_offset
        offsets -= mean_offset[:, None]
        var = np.eye(rank) - cross.T @ cross + (offsets * timing) @ offsets.T
        transform = np.linalg.cholesky(var)
        learned = factors[:, :, :rank]
        mu = mu + learned @ delta
        factors = np.concatenate([learned @ transform, factors[:, :, rank:]], axis=2)
    if report is not None:
        report.update(thermometer_ticks=k*_WIDTH, thermometer_trust=float(trust),
                      thermometer_timing=timing.tolist(), timing_log_range=float(np.ptp(ll)),
                      calibration_switch_ceiling=float(cal['o6_ceiling'][len(y)]))
    return mu, factors, (curves, logp), old
