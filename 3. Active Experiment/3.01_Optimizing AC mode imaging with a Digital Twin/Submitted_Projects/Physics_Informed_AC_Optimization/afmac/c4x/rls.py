"""Recursive least squares with forgetting, for the line-level gain response.

Model (stable region):  y = log(amp_err) = theta0 + theta1 * log(K) + theta2 * x_topo
with x_topo = log(slope_p95 / slope_ref) (the line's own surface steepness, so a steeper
line is not attributed to the gain).  The saved data give theta1 ~ -1 (err = a/K).

Standard update (phi: features, lam: forgetting factor):
    L     = P phi / (lam + phi' P phi)
    theta = theta + L (y - phi' theta)
    P     = (P - L phi' P) / lam
Safeguards: P kept symmetric, its trace capped (no wind-up when lam < 1 and the input does
not change), a minimum denominator, non-finite inputs skipped, and a robust (Huber) weight
on large residuals so one topographic outlier does not move the model.
Predictions are made before the update (``predict`` then ``update``), and the residual
statistics give the model's own measure of reliability.
"""
from __future__ import annotations

import math

import numpy as np


class RLS:
    def __init__(self, n, lam=0.95, p0=10.0, theta0=None, p_max=1e3, huber=2.5, sigma0=0.1):
        self.n, self.lam, self.p_max, self.huber = n, lam, p_max, huber
        self.theta = np.zeros(n) if theta0 is None else np.asarray(theta0, float).copy()
        self.P = np.eye(n) * p0
        self.sigma = sigma0                 # EWMA of residual scale (log units)
        self.count, self.resid = 0, []

    def predict(self, phi):
        phi = np.asarray(phi, float)
        y = float(phi @ self.theta)
        s = math.sqrt(max(float(phi @ self.P @ phi), 0.0) * self.sigma ** 2 + self.sigma ** 2)
        return y, s

    def update(self, phi, y):
        phi = np.asarray(phi, float)
        if not (np.all(np.isfinite(phi)) and math.isfinite(y)):
            return None
        yp = float(phi @ self.theta)
        e = y - yp
        w = 1.0
        if self.count >= 3 and abs(e) > self.huber * self.sigma:
            w = self.huber * self.sigma / abs(e)          # Huber weight
        Pphi = self.P @ phi
        den = max(self.lam + w * float(phi @ Pphi), 1e-12)
        L = w * Pphi / den
        self.theta = self.theta + L * e
        self.P = (self.P - np.outer(L, Pphi)) / self.lam
        self.P = 0.5 * (self.P + self.P.T)
        tr = float(np.trace(self.P))
        if tr > self.p_max:
            self.P *= self.p_max / tr
        if self.count >= 1:                     # the first residual reflects the prior, not the noise
            self.sigma = math.sqrt(0.8 * self.sigma ** 2 + 0.2 * min(e * e, (4 * self.sigma) ** 2))
        self.sigma = max(self.sigma, 0.02)
        self.count += 1
        self.resid.append(e)
        return e

    def inflate(self, factor=10.0):
        """Model invalidation: keep the estimate, forget its confidence."""
        self.P = self.P * factor
        tr = float(np.trace(self.P))
        if tr > self.p_max:
            self.P *= self.p_max / tr

    def cond(self):
        return float(np.linalg.cond(self.P))


class CUSUM:
    """Two-sided CUSUM on standardized residuals (Page 1954): a persistent shift, not one outlier."""

    def __init__(self, k=0.5, h=4.0):
        self.k, self.h = k, h
        self.pos = self.neg = 0.0

    def update(self, z):
        self.pos = max(0.0, self.pos + z - self.k)
        self.neg = max(0.0, self.neg - z - self.k)
        if self.pos > self.h:
            self.pos = self.neg = 0.0
            return +1
        if self.neg > self.h:
            self.pos = self.neg = 0.0
            return -1
        return 0
