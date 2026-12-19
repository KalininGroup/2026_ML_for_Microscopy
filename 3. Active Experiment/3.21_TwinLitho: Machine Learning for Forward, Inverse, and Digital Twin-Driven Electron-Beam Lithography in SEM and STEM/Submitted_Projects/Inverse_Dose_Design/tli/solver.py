"""Threshold-aware inverse dose design.

The upstream baseline fits the exposure to 1.4 x target with a squared error.
That asks every exposed pixel to sit at one value, which a blurred dose cannot
reach near edges, and it spends its effort on pixels that already develop
correctly. Development is a threshold at exposure 1, so what matters is only
which side of 1 each pixel falls on.

This solver penalises each pixel by how far it is from the correct side of the
threshold, with a safety margin, using a smooth hinge (softplus):

    inside  (target = 1):  softplus(k * ((1 + m) - E)) / k
    outside (target = 0):  softplus(k * (E - (1 - m))) / k

plus a small dose cost lam * mean(dose). Pixels already on the right side by
more than the margin cost almost nothing. The problem is solved with bounded
L-BFGS-B, which enforces 0 <= dose <= cap exactly. Gradients use the
simulator's own adjoint, so no autodiff is needed.

Several simulators may be passed: the loss is then averaged over them, which
gives a plan that is robust to a set of process conditions.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

# Chosen on our validation layouts (scripts/tune_solver.py, results/tuning.csv).
DEFAULTS = dict(k=24.0, margin=0.10, lam=1e-3, maxiter=200)


def margin_loss(sims, target, dose, k, margin, lam, weights=None):
    """Return (loss, gradient) of the averaged smooth-hinge objective."""
    t = np.asarray(target, bool)
    sign = np.where(t, -1.0, 1.0)
    offset = np.where(t, 1.0 + margin, -(1.0 - margin))
    w = np.full(len(sims), 1.0 / len(sims)) if weights is None else np.asarray(weights, float)
    n = t.size
    value, grad = 0.0, np.zeros_like(dose)
    for wi, sim in zip(w, sims):
        e = sim.forward(dose)
        z = sign * e + offset          # > 0 means on the wrong side (or inside the margin)
        value += wi * np.logaddexp(0.0, k * z).sum() / (k * n)
        grad += wi * sim.adjoint(expit(k * z) * sign) / n
    value += lam * dose.mean()
    grad += lam / n
    return value, grad


def margin_inverse(sims, target, initial=None, k=DEFAULTS['k'], margin=DEFAULTS['margin'],
                   lam=DEFAULTS['lam'], maxiter=DEFAULTS['maxiter'], weights=None, options=None):
    """Optimise a bounded dose map for `target` under one or more simulators.

    Returns (dose, info) where info holds the final loss and iteration count.
    """
    if not isinstance(sims, (list, tuple)):
        sims = [sims]
    target = np.asarray(target, float)
    cap = sims[0].process.cap
    x0 = np.clip(1.6 * target if initial is None else np.asarray(initial, float), 0, cap)

    def fun(x):
        v, g = margin_loss(sims, target, x.reshape(target.shape), k, margin, lam, weights)
        return v, g.ravel()

    res = minimize(fun, x0.ravel(), jac=True, method='L-BFGS-B',
                   bounds=[(0.0, cap)] * target.size,
                   options=dict(maxiter=maxiter, maxcor=20, **(options or {})))
    dose = np.clip(res.x.reshape(target.shape), 0, cap)
    return dose, dict(loss=float(res.fun), iterations=int(res.nit))
