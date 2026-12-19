"""Transient estimator, spatial regression, and energy-space uncertainty."""
from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import expm, cho_factor, cho_solve
from scipy.spatial.distance import cdist

from .physics import weights

LEVELS = np.array([0, 0.5, 1, 1.6, 2.3, 3.2, 4.5, 6, 8, 10, 13, 16, 20, 25, 30])
SIGMA = 0.04  # nominal Hz, not a query of the simulator's noise profile
DECAY = np.where(LEVELS > 3.2, np.exp(-(LEVELS-2.3)/1.3), 0.)


@lru_cache
def transition(dt, f0):
    """Linearised PLL. Observations in order: phase, drive (not integral)."""
    kp, ki, gamma = 8, 300, np.pi*f0/3000
    h = np.array([[1., 0.], [kp, 1.]])
    a = np.array([[-gamma-2*np.pi*kp, -2*np.pi], [ki, 0.]])
    m = h @ expm(a*dt) @ np.linalg.inv(h)
    b = np.array([0., 1.]) - m[:, 1]
    # GLS includes noise in the previous state as well as the new readout.
    r = np.diag([0.002**2, SIGMA**2])
    gain = np.linalg.solve(r + m @ r @ m.T, b)
    return m, gain / (gain @ b)


def equilibrium(log, probe, correct=True):
    """Only invert constant-height dwells; the first reading per plane settles."""
    values = np.array([r.drive for r in log])
    if correct:
        for i, (p, q) in enumerate(zip(log, log[1:]), 1):
            if q.z == p.z and q.dwell < 0.1:
                m, gain = transition(q.dwell, probe.f0)
                values[i] = gain @ ([q.phase, q.drive] - m @ [p.phase, p.drive])
    return values


def kernel(dist, length):
    r = np.sqrt(3.) * dist/length
    return (1+r)*np.exp(-r)


def plane_gp(points, y, xy, level, *, pool=False):
    """Ordinary kriging, plug-in variance and a constant unknown plane mean."""
    n = len(y)
    mean = y.mean()
    centered = y - mean
    # Do not fit spatial structure to apparent spread at the noise floor.
    power = max(0., np.var(y, ddof=1) - SIGMA**2)
    if pool or power < SIGMA**2 * (2/(n-1))**0.5:
        return np.full(len(xy), mean), np.full(len(xy), (SIGMA**2+power)/n), 0.
    length = min(5., 2.2 + level*0.45)
    d = cdist(points, points)
    cov = kernel(d, length)*power + np.eye(n)*SIGMA**2
    factor = cho_factor(cov)
    one = cho_solve(factor, np.ones(n))
    denom = one.sum()
    mu = mean + (one @ centered)/denom
    cross = kernel(cdist(points, xy), length)*power
    predicted = mu + (cho_solve(factor, y-mu) @ cross)
    resid = power - np.sum(cross * cho_solve(factor, cross), axis=0)
    var = np.maximum(0, resid) + (1-one@cross)**2/denom
    return predicted, var, power


@lru_cache
def transform(probe, heights):
    # Natural cubic cardinal functions: integration is linear in plane values.
    fine = np.linspace(0, 30, 1501)
    basis = CubicSpline(LEVELS, np.eye(len(LEVELS)), bc_type="natural")(fine)
    return weights(fine, heights, probe) @ basis


def reconstruct(log, xy, heights, probe, *, correct=True, rank_one=True):
    w = transform(probe, tuple(heights))
    df = equilibrium(log, probe, correct)
    xyz = np.array([(r.x, r.y, r.z) for r in log])
    means, variances = [], []
    for z in LEVELS:
        sel = xyz[:, 2] == z
        pred, var, _ = plane_gp(xyz[sel, :2], df[sel], xy, z, pool=z > 3.2)
        means.append(pred)
        variances.append(var)
    means = np.array(means)
    variances = np.array(variances)
    total = w @ means
    near_w = w[:, :6].copy()
    if rank_one:
        # Continue only the *contrast*, not the absolute force curve.
        extra = w @ DECAY
        total += extra[:, None]*(means[4] - means[4].mean())
        near_w[:, 4] += extra
    # Working error model: partly correlated near-plane interpolation errors
    # and unresolved spatial structure in the pooled background.
    independent = near_w**2 @ variances[:6]
    coherent = (np.abs(near_w) @ np.sqrt(variances[:6]))**2
    far = w[:, 6:] @ means[6:]
    contrast_var = (independent+coherent)/2 + (0.015*far)**2
    sd = np.sqrt(contrast_var + w[:, 6:]**2 @ variances[6:])
    return dict(total=total, sd=sd, contrast_var=contrast_var)


def split(total, xy):
    """Spatially constant corner reference. A convention, not a unique split."""
    mask = (np.abs(xy - 9.95) >= 7.5).all(axis=1)
    bulk = np.broadcast_to(total[:, mask].mean(axis=1, keepdims=True), total.shape)
    return dict(bulk=bulk, apex=total-bulk)
