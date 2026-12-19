"""Gaussian-process models for Challenge 2 over x = (ln A0, r), normalised to [0, 1].

* ``MarginGP``: the phase margin 90 - max phase (deg) of each settled line, clipped to
  [-20, 30] (deep attractive lines carry little information about where the boundary is).
  P(stable) = P(margin >= m_req) = Phi((mu - m_req) / sd).  This is a model probability,
  not a guarantee: it is used to propose points, never to accept one.
* ``ForceGP``: ln(peak force) of settled repulsive lines.
* ``StableClassifier``: logistic regression on the same inputs, for the offline comparison
  (scripts/c2x_models.py); it needs both classes.

Kernels: constant x Matern(nu) + white noise, with fitted length scales bounded below so
one line cannot make the surface arbitrarily rough.
"""
from __future__ import annotations

import math

import numpy as np

NM = 1e-9


class Box:
    def __init__(self, A0_lo, A0_hi, r_lo=0.05, r_hi=0.95):
        self.a = (math.log(A0_lo), math.log(A0_hi))
        self.r = (r_lo, r_hi)

    def norm(self, A0, r):
        A0, r = np.atleast_1d(A0).astype(float), np.atleast_1d(r).astype(float)
        return np.column_stack([(np.log(A0) - self.a[0]) / (self.a[1] - self.a[0]),
                                (r - self.r[0]) / (self.r[1] - self.r[0])])


def _gpr(nu, noise):
    import warnings
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    k = ConstantKernel(1.0, (1e-2, 1e2)) * Matern(length_scale=[0.3, 0.3], length_scale_bounds=(0.08, 5.0), nu=nu) \
        + WhiteKernel(noise, (1e-4, 1.0))
    return GaussianProcessRegressor(kernel=k, normalize_y=True, n_restarts_optimizer=2, random_state=0)


class MarginGP:
    lo, hi = -20.0, 30.0

    def __init__(self, box: Box, nu=2.5):
        self.box, self.nu, self.model = box, nu, None

    def fit(self, A0, r, margin):
        y = np.clip(np.asarray(margin, float), self.lo, self.hi)
        self.model = _gpr(self.nu, 0.05).fit(self.box.norm(A0, r), y)
        return self

    def predict(self, A0, r):
        mu, sd = self.model.predict(self.box.norm(A0, r), return_std=True)
        return mu, np.maximum(sd, 1e-6)

    def p_stable(self, A0, r, m_req):
        from scipy.stats import norm
        mu, sd = self.predict(A0, r)
        return norm.cdf((mu - m_req) / sd)


class ForceGP:
    def __init__(self, box: Box, nu=2.5):
        self.box, self.nu, self.model = box, nu, None

    def fit(self, A0, r, fmax):
        y = np.log(np.maximum(np.asarray(fmax, float), 1e-11))
        self.model = _gpr(self.nu, 0.05).fit(self.box.norm(A0, r), y)
        return self

    def predict(self, A0, r):
        mu, sd = self.model.predict(self.box.norm(A0, r), return_std=True)
        return mu, np.maximum(sd, 1e-6)


class StableClassifier:
    def __init__(self, box: Box):
        self.box, self.model = box, None

    def fit(self, A0, r, stable):
        from sklearn.linear_model import LogisticRegression
        y = np.asarray(stable, int)
        if len(set(y)) < 2:
            raise ValueError("one class only")
        x = self.box.norm(A0, r)
        self.model = LogisticRegression(C=10.0).fit(np.column_stack([x, x[:, 0] * x[:, 1]]), y)
        return self

    def p_stable(self, A0, r):
        x = self.box.norm(A0, r)
        return self.model.predict_proba(np.column_stack([x, x[:, 0] * x[:, 1]]))[:, 1]


def constrained_ei(mu_f, sd_f, best_lnf, p_ok):
    """Expected decrease of ln(force) below the best stable measured value, times P(stable)."""
    from scipy.stats import norm
    z = (best_lnf - mu_f) / sd_f
    ei = (best_lnf - mu_f) * norm.cdf(z) + sd_f * norm.pdf(z)
    return np.maximum(ei, 0.0) * p_ok
