"""Causal rate reliability model using the existing learned thermal and bend bank.

Input rates must be computed by slope.observe on each released, paid patch.
No access to an actual onset, stress label, device identity or future reading.
"""
import numpy as np

import posterior
from process import interp
from slope import PLANE_EDGE_SD


def _prior(original):
    """A single prior over bend and marker histories, shared by all arms."""
    if original.shape != (100, 5):
        raise ValueError("Expected the learned 100-curve by 5-creep bank")
    # 20 sign, pole and magnitude combinations for each of five timing bins.
    diffuse = np.array([.35, .115, .07, .115, .35])
    p = .50 * np.exp(original) + .30 * np.repeat(diffuse / 20., 20)[:, None] * diffuse
    p[40:60, 2] += .20 / 20.
    return np.log(p)


def _models(method, ordinals):
    """(Prior mass, covariance of the unobserved rate error, nm²/s²)."""
    eye = np.eye(len(ordinals))
    if method in ('robust', 'robust_rate'):
        return ((1., .065**2 * eye),)
    if method == 'matched':
        return ((1., np.zeros_like(eye)),)
    if method != 'hybrid':
        raise ValueError("Unknown rate model")
    # Preserve original visit parity when an earlier rate was unavailable.
    sign = np.where(np.asarray(ordinals) % 2 == 0, 1., -1.)
    return ((.75, np.zeros_like(eye)),
            (.15, .14**2 * np.outer(sign, sign) + .025**2 * eye),
            (.10, .14**2 * eye))


def _combine(V, delta, selector, a, logp, models):
    """Joint model and history integration, with normalized Gaussian evidence."""
    rhs = np.column_stack((delta, np.eye(len(delta))[:, selector]))
    log_joint, solvers = [], []
    for mass, extra in models:
        cov = V.copy()
        cov[-len(extra):, -len(extra):] += extra
        sign, logdet = np.linalg.slogdet(cov)
        if sign <= 0:
            raise ValueError("Nonpositive observation covariance")
        sol = np.linalg.solve(cov, rhs)
        # Model-specific terms cannot be discarded when comparing covariances.
        base = np.log(mass) - .5 * (logdet + delta @ sol[:, 0])
        score = sol[selector, 0] @ a - .5*np.sum(a * (sol[selector, 1:] @ a), axis=0)
        log_joint.append(logp.ravel() + base + score)
        solvers.append(sol)
    logs = np.asarray(log_joint)
    prob = np.exp(logs - logs.max())
    prob /= prob.sum()
    residual = np.zeros_like(delta)
    for row, sol in zip(prob, solvers):
        residual += row.sum() * sol[:, 0] - sol[:, 1:] @ (a @ row)
    return residual, prob.sum(0).reshape(logp.shape), prob.sum(1)


def update(bundle, centers, positions, now, ordinal, slopes=None, method='hybrid', report=None):
    """Return the physical command for a single released observation prefix."""
    mu, F, (curves, base_logp), old = bundle
    if old:
        raise ValueError("Use the learned broad thermal state")
    n = len(centers)
    if method == 'levels':
        slopes = [None] * n
    if slopes is None or not len(positions) == len(ordinal) == len(slopes) == n:
        raise ValueError("Expected one rate or None for each accepted XYZ fit")
    logp = _prior(base_logp)
    active = [(i, rate) for i, rate in enumerate(slopes) if rate is not None]
    if report is not None:
        report.update(rate_count=len(active))
    if not active:
        state = mu, F, (curves, logp), old
        return posterior.update(state, list(centers), positions, now, 'learned', ordinal)
    t = np.asarray(centers, float)
    order = np.asarray(ordinal)
    if np.ceil(t[-1]) >= now[0] or np.any(np.diff(t) <= 0) or np.any(np.diff(order) <= 0):
        raise ValueError("Invalid marker chronology")
    p, q = 3*n, len(active)
    J = np.empty((p + q, F.shape[-1]))
    J[:p] = interp(F, t).reshape(p, -1)
    delta = np.empty(p + q)
    delta[:p] = (np.asarray(positions) - interp(mu, t)).ravel()
    V = np.zeros((p + q, p + q))
    V[:p, :p] = np.kron(np.eye(n) + 1., np.diag(np.array([1.8, 1.8, .215])**2))
    V[2:p:3, 2:p:3] += .21**2
    plane = np.zeros((p + q, 2))
    selector = np.r_[np.arange(2, p, 3), np.arange(p, p + q)]
    D = np.zeros((n + q, *logp.shape))
    D[:n] = interp(curves.T, t)[:, :, None] + order[:, None, None] * posterior.WIDE_CREEP

    for j, (i, rate) in enumerate(active):
        if (abs(rate.center - t[i]) > 1.e-8 or rate.release > now[0]
                or rate.ticks[-1] >= now[0]):
            raise ValueError("Unreleased or misaligned marker rate")
        u, w = rate.ticks, rate.weights
        row, xyz = p+j, slice(3*i, 3*i+3)
        J[row] = w @ F[u, 2]
        delta[row] = rate.value - w @ mu[u, 2]
        plane[xyz] = rate.plane[:3]
        plane[row] = rate.plane[3]
        V[row, row] = rate.variance
        V[xyz, row] = V[row, xyz] = rate.xyz_cross
        D[n+j] = (curves[:, u] @ w)[:, None]
    V += J @ J.T + PLANE_EDGE_SD**2 * (plane @ plane.T)
    if method=='tempered':
        # For each physical component double only the conditional covariance of rates given XYZ.
        extra=V[p:,p:] - V[p:,:p] @ np.linalg.solve(V[:p,:p],V[:p,p:])
        models=((1.,(extra+extra.T)*.5),)
    else:
        models = _models(method, [order[i] for i, _ in active])
    residual, mass, device_prob = _combine(
        V, delta, selector, D.reshape(n + q, -1), logp, models)
    if report is not None:
        report.update(model_probabilities=device_prob.tolist(),
                      positive_mass=float(mass[curves[:, -1] > 0.].sum()),
                      creep_per_visit=float(mass.sum(0) @ posterior.WIDE_CREEP))
    # The nuisance velocity and spatial tilt never enter the commanded motion.
    estimate = mu[now] + F[now] @ (J.T @ residual)
    estimate[:, 2] += mass.sum(1) @ curves[:, now]
    return estimate
