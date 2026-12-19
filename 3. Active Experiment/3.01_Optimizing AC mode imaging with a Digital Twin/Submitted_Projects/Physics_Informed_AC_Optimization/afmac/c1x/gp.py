"""Gaussian-process surrogates for algorithm C (scikit-learn, Matern kernels).

Inputs are the two search coordinates, normalised to [0, 1] over the search box:
u = ln A0 and r. The gain is not a GP input: its cliff is a discontinuity a smooth model
cannot learn without crossing it (see safety.gain_ceiling).

Force model:   y = ln(max(MaxForce, 0) + 0.05 nN)  - zero and negative peaks (no contact)
               all map to the floor instead of being dropped.
               Prior mean from physics: ln(c * k A0 sqrt(1 - r^2) / Q + floor), with the one
               coefficient c fitted to the data, so the GP only learns the residual.
Quality model: y = ln(observable loss), zero prior mean (data mean removed).
Noise: a WhiteKernel fitted by marginal likelihood (line-to-line scatter of one pixel's
worst case is large; observed log scatter ~0.3).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from afmac.c1x import features

F_FLOOR = 0.05e-9


class Box:
    """Search box in (ln A0, r)."""

    def __init__(self, A0_lo, A0_hi, r_lo=0.3, r_hi=0.95):
        self.lo = np.array([math.log(A0_lo), r_lo])
        self.hi = np.array([math.log(A0_hi), r_hi])

    def norm(self, A0, r):
        x = np.column_stack([np.log(np.atleast_1d(A0)), np.atleast_1d(r)])
        return (x - self.lo) / (self.hi - self.lo)

    def denorm(self, z):
        x = self.lo + np.asarray(z) * (self.hi - self.lo)
        return np.exp(x[..., 0]), x[..., 1]


def _kernel(nu, n_dims=2):
    return ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=[0.3] * n_dims,
                                                     length_scale_bounds=(0.05, 5.0), nu=nu) \
        + WhiteKernel(0.05, (1e-4, 1.0))


class ForceGP:
    def __init__(self, inst, box: Box, nu: float = 2.5, physics_mean: bool = True):
        self.inst, self.box, self.nu, self.physics_mean = inst, box, nu, physics_mean
        self.c = None

    def _scale(self, A0, r):
        return np.array([features.force_scale(self.inst.k, self.inst.q, a, rr)
                         for a, rr in zip(np.atleast_1d(A0), np.atleast_1d(r))])

    def _prior(self, A0, r):
        if not self.physics_mean:
            return np.full(len(np.atleast_1d(A0)), self.offset)
        return np.log(self.c * self._scale(A0, r) + F_FLOOR)

    def fit(self, A0, r, fmax):
        A0, r, fmax = map(np.asarray, (A0, r, fmax))
        y = np.log(np.clip(fmax, 0, None) + F_FLOOR)
        if self.physics_mean:
            touch = fmax > 2 * F_FLOOR
            s = self._scale(A0, r)
            # one coefficient, from the lines that touched (otherwise a small default)
            self.c = float(np.median(fmax[touch] / s[touch])) if touch.any() else 0.05
        else:
            self.offset = float(np.mean(y))
        resid = y - self._prior(A0, r)
        self.gp = GaussianProcessRegressor(_kernel(self.nu), normalize_y=False, n_restarts_optimizer=2,
                                           random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp.fit(self.box.norm(A0, r), resid)
        return self

    def predict(self, A0, r):
        """Mean and standard deviation of ln(MaxForce + floor)."""
        m, sd = self.gp.predict(self.box.norm(A0, r), return_std=True)
        return m + self._prior(A0, r), sd

    def upper(self, A0, r, beta=2.0):
        m, sd = self.predict(A0, r)
        return np.exp(m + beta * sd) - F_FLOOR


class QualityGP:
    """GP on ln(loss). Besides (ln A0, r) it sees the physics feature reserve/relief =
    A0(1-r)/relief (clipped to 2, scaled to [0, 1]) as a third input with its own length
    scale: the tracking reserve, not A0 or r alone, decides whether the tip can follow a
    downhill edge, so the model can carry what it learns along that direction."""

    def __init__(self, box: Box, nu: float = 2.5, relief: float | None = None):
        self.box, self.nu, self.relief = box, nu, relief

    def _x(self, A0, r):
        z = self.box.norm(A0, r)
        if not self.relief:
            return z
        rho = np.clip(np.atleast_1d(A0) * (1 - np.atleast_1d(r)) / self.relief, 0, 2) / 2
        return np.column_stack([z, rho])

    def fit(self, A0, r, loss):
        y = np.log(np.asarray(loss))
        self.mu = float(y.mean())
        X = self._x(A0, r)
        self.gp = GaussianProcessRegressor(_kernel(self.nu, X.shape[1]), n_restarts_optimizer=2,
                                           random_state=0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.gp.fit(X, y - self.mu)
        return self

    def predict(self, A0, r):
        m, sd = self.gp.predict(self._x(A0, r), return_std=True)
        return m + self.mu, sd


def expected_improvement(mu, sd, best, xi=0.01):
    """EI for minimisation of ln(loss); ``best`` is the incumbent's ln(loss)."""
    from scipy.stats import norm
    sd = np.maximum(sd, 1e-9)
    z = (best - xi - mu) / sd
    return (best - xi - mu) * norm.cdf(z) + sd * norm.pdf(z)
