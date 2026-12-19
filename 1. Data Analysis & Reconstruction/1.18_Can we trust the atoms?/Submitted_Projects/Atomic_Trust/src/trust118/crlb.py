"""Per-column Cramer-Rao position bound and an empirical noise model of the ladder.

The noise model of level k is estimated without ground truth: the difference between level k
and level 0 (highest signal) of the same scene gives the variance as a function of intensity,
fitted as var = alpha * I + beta (Poisson-like plus Gaussian part). The same model re-noises
level 0 to measure the bias and spread of every method (see `study.bias_variance`).
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares


def noise_model(level0, levelk, nbins=20):
    mu = gaussian_filter(level0, 0.7)
    d = levelk - level0
    edges = np.quantile(mu, np.linspace(0, 1, nbins + 1))
    idx = np.clip(np.searchsorted(edges, mu.ravel(), side="right") - 1, 0, nbins - 1)
    m = np.array([mu.ravel()[idx == b].mean() for b in range(nbins)])
    v = np.array([d.ravel()[idx == b].var() for b in range(nbins)])
    design = np.column_stack([np.clip(m, 0, None), np.ones_like(m)])
    (alpha, beta_), *_ = np.linalg.lstsq(design, v, rcond=None)
    return float(max(alpha, 0.0)), float(max(beta_, 1e-10))


def renoise(rng, level0, alpha, beta_):
    var = alpha * np.clip(gaussian_filter(level0, 0.7), 0, None) + beta_
    return level0 + rng.normal(0, 1, level0.shape) * np.sqrt(var)


def fit_column(img, cx, cy, r=4):
    """Fit A exp(-r^2 / 2 s^2) + b around a column; return (A, s, b, x0, y0)."""
    h, w = img.shape
    c0, c1 = max(int(round(cx)) - r, 0), min(int(round(cx)) + r + 1, w)
    r0, r1 = max(int(round(cy)) - r, 0), min(int(round(cy)) + r + 1, h)
    yy, xx = np.mgrid[r0:r1, c0:c1]
    v = img[r0:r1, c0:c1]

    def res(p):
        a, s, b, x0, y0 = p
        return (a * np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * s * s)) + b - v).ravel()

    p0 = [max(v.max() - v.min(), 1e-3), 1.5, v.min(), cx, cy]
    try:
        sol = least_squares(res, p0, bounds=([0, 0.5, -np.inf, cx - 2, cy - 2],
                                             [np.inf, 6, np.inf, cx + 2, cy + 2]))
        return sol.x
    except (ValueError, np.linalg.LinAlgError):
        return np.array(p0)


def crlb_rms(a, s, b, alpha, beta_, r=None):
    """Bound (px) on the 2D RMS position error of an isolated isotropic Gaussian column under
    heteroscedastic Gaussian noise var = alpha mu + beta, with A, s, b known (optimistic)."""
    r = r or int(np.ceil(3 * s))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    g = np.exp(-(xx ** 2 + yy ** 2) / (2 * s * s))
    mu = a * g + b
    var = alpha * np.clip(mu, 0, None) + beta_
    dx, dy = a * g * xx / (s * s), a * g * yy / (s * s)
    fisher = np.array([[np.sum(dx * dx / var), np.sum(dx * dy / var)],
                       [np.sum(dx * dy / var), np.sum(dy * dy / var)]])
    return float(np.sqrt(np.trace(np.linalg.inv(fisher))))
