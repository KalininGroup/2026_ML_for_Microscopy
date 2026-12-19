"""Regional experimental design. Only paid readings and instrument constants enter."""
from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.spatial.distance import cdist
from scipy.stats import qmc

from .policy import COUNTS, Policy
from .reconstruct import (DECAY, LEVELS, SIGMA, equilibrium, kernel,
                          reconstruct, transform)
from .reference import grid

CENTER = 9.95
REGIONS = ("ring", "corners", "ring_2_5", "ring_3_5")
N_LOCAL = 4
N_NEAR = 6


def region_weights(xy):
    """Four normalized center-minus-region functionals on a geometric grid."""
    offset = xy - CENTER
    r = np.linalg.norm(offset, axis=1)
    center = r <= 1
    corners = (np.abs(offset) >= 7.5).all(axis=1)
    others = [(r > 1) & (r <= 3), corners, (r > 1) & (r <= 2.5), (r > 1) & (r <= 3.5)]
    return np.stack([center/center.sum() - mask/mask.sum() for mask in others])


def circle(radius, n, angle):
    theta = angle + np.arange(n)*2*np.pi/n
    return CENTER + radius*np.stack([np.cos(theta), np.sin(theta)], axis=1)


def stencil(j):
    """Disk and two equal-area annular bands; interlace them over three packets."""
    # The three representative radii are midpoints in squared radius.
    return np.vstack([circle(np.sqrt(r2), 4, (j + 2*i)*np.pi/8)
                      for i, r2 in enumerate((0.5, 3., 7.))]).reshape(3, 4, 2).transpose(
                          1, 0, 2).reshape(3, 4, 2)


def candidates(j):
    angles = (j % 6)*np.pi/24
    rings = [circle(r, n, angles) for r, n in ((0.6, 8), (1.4, 12), (2.1, 16), (2.7, 16))]
    corners = CENTER + np.array([[sx*d, sy*d] for d in (8., 9.)
                                 for sx in (-1, 1) for sy in (-1, 1)])
    return np.vstack([*rings, corners])


@lru_cache(maxsize=1)
def design_grid(xy_spec):
    """Use only grid coordinates, not the dense signal or reference values."""
    xy = grid({"xy_A": xy_spec})
    w = region_weights(xy)[:2]
    keep = np.any(w != 0, axis=0)
    return xy[keep], w[:, keep]


@lru_cache(maxsize=N_NEAR)
def roi_prior(xy_spec, j):
    xy, w = design_grid(xy_spec)
    length = min(5., 2.2 + 0.45*LEVELS[j])
    cov = kernel(cdist(xy, xy), length)
    return np.sum((w @ cov)*w, axis=1)


def select_local(xy_spec, j, observed, power, gap, coefficient, slots=N_LOCAL, *, trace=None):
    """Greedy reduction in uncertainty of two signed differences, not point variance.

    Condition on previous samples and scheduled general-purpose points, counting
    the new local sites as noisy observations. The kriging mean is unknown.
    The score downweights a gap already large relative to its interpolation SD.
    """
    region_xy, w = design_grid(xy_spec)
    length = min(5., 2.2 + 0.45*LEVELS[j])
    prior = roi_prior(xy_spec, j)
    choices = candidates(j)
    remaining = cdist(choices, observed).min(axis=1) > 1e-6
    choices = choices[remaining]
    out = []
    for _ in range(slots):
        # Conditional covariance, with the ordinary-kriging intercept correction.
        cov = kernel(cdist(observed, observed), length) + np.eye(len(observed))*SIGMA**2/power
        solver = cho_factor(cov)
        ones = cho_solve(solver, np.ones(len(observed)))
        denom = ones.sum()
        obs_new = kernel(cdist(observed, choices), length)
        contrast_obs = w @ kernel(cdist(region_xy, observed), length)
        contrast_new = w @ kernel(cdist(region_xy, choices), length)
        a = cho_solve(solver, obs_new)
        b = cho_solve(solver, contrast_obs.T)
        r = -contrast_obs @ ones
        t = 1 - ones @ obs_new
        source_var = 1 - np.sum(obs_new*a, axis=0) + t*t/denom + SIGMA**2/power
        cross = contrast_new - contrast_obs @ a + np.outer(r, t)/denom
        diff_var = prior - np.sum(contrast_obs*b.T, axis=1) + r*r/denom
        scale = coefficient**2 * power
        gain = scale * cross**2 / source_var
        risk = gap**2 + scale*np.maximum(diff_var, 0.) + 1e-12
        score = np.sum(gain / risk[:, None], axis=0)
        best = np.argmax(score)
        if trace is not None:
            # Optional, read-only explanation of the existing greedy choice. No
            # additional observation is made between choices in the same batch.
            trace.append((choices.copy(), score.copy(), int(best)))
        out.append(choices[best])
        observed = np.vstack((observed, choices[best]))
        choices = np.delete(choices, best, axis=0)
    return np.array(out)


def acquire(meter, method, probe, p, *, slots=N_LOCAL, packets=3):
    """Up to three matched packets. The dose study varies only active XY slots."""
    if method not in ("fixed", "sobol", "targeted", "active"):
        raise ValueError(method)
    if packets not in (1, 2, 3):
        raise ValueError("Regional policies support 1 to 3 packets")
    if slots not in range(N_LOCAL + 1) or (method != "active" and slots != N_LOCAL):
        raise ValueError("Only active supports a variable dose, from 0 to 4 slots")
    if slots == 0:
        method = "fixed"
    policy = Policy("fixed", probe, p)
    xy_spec = tuple(p["xy_A"])
    xy = grid(p)
    w = region_weights(xy)[:2]
    coeff = transform(probe, (0,))[0].copy()
    coeff[4] += coeff @ DECAY
    if method == "sobol":
        sobol = [0.5 + 18.9*qmc.Sobol(2, scramble=True, seed=31337+j).random_base2(6)
                 for j in range(len(LEVELS))]
    decisions = []
    for packet in range(packets):
        feedback = method == "active" and packet > 0
        if feedback:
            history = meter.history
            pred = reconstruct(history, xy, [0], probe)
            gap = w @ pred["total"][0]
            df = equilibrium(history, probe)
            xyz = np.array([(r.x, r.y, r.z) for r in history])
            decisions.append(dict(after=len(history), estimated_gaps_meV=(1000*gap).tolist()))
        for j, (z, count) in enumerate(zip(LEVELS, COUNTS)):
            local = method in ("targeted", "active") and j < N_NEAR
            if method == "sobol":
                points = sobol[j][packet*count:(packet+1)*count]
            else:
                n = count - slots if local else count
                points = np.array([policy.choose(j) for _ in range(n)])
            if local:
                if feedback:
                    sel = xyz[:, 2] == z
                    obs = np.vstack((xyz[sel, :2], points))
                    power = max(SIGMA**2, np.var(df[sel], ddof=1) - SIGMA**2)
                    extra = select_local(xy_spec, j, obs, power, gap, coeff[j], slots)
                else:
                    extra = stencil(j)[packet, :slots]
                points = np.vstack((points, extra))
            for i, (x, y) in enumerate(points):
                meter.measure(x, y, z, 0.035 if i else 0.135)
        last = meter.history[-1]
        if last.index != 100*(packet+1) or not np.isclose(last.seconds, 5*(packet+1), atol=1e-8, rtol=0):
            raise RuntimeError("Budget mismatch")
    return decisions
