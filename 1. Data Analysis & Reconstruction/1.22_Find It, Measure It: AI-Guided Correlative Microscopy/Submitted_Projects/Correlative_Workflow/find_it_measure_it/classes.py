"""Fit a two-component Gaussian mixture and compute Ashman separation."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm
from sklearn.mixture import GaussianMixture

D_THRESHOLD = 2.0
# Results for case f recorded in studies/outputs/case_classes.txt (the slow test
# reproduces them) and case_classes_n90.txt.
CASE_F_VALIDATION = (
    "never split a single class into fields of 256 × 256 points (0% of seeds in the three "
    "single-class "
    "worlds) and, in the asymmetric world with d' = 3, produced two classes for only 50% of seeds: "
    "the error is toward fewer classes"
)
# Ashman separation does not consider weights. In small fields, a narrow tail
# component can cross the threshold.
CASE_F_VALIDATION_90 = (
    "in fields of 90 × 90 points, the rule split the one-class Gaussian and the d' = 1 world "
    "in 10% "
    "of seeds each, always with the smaller component at 3.5% of the weight or less; in splits of "
    "the d' worlds from 2 to 4, the smaller component had 18% of the weight or more"
)


@dataclass
class TwoComponentMixture:
    """Parameters and diagnostics for a fitted two-component Gaussian mixture."""

    mu: np.ndarray  # (2,), in ascending order: component 0 has the lower mean
    sd: np.ndarray  # (2,)
    weight: np.ndarray  # (2,)
    D: float  # √2 |μ1 − μ0| ÷ √(σ0² + σ1²)
    converged: bool

    def logv(self, x: np.ndarray) -> np.ndarray:
        """Return log N(x; μk, σk) for each component, without its weight."""
        axis = (slice(None),) + (None,) * np.ndim(x)
        return norm.logpdf(x, self.mu[axis], self.sd[axis])

    def labels(self, x: np.ndarray) -> np.ndarray:
        """Return 1 where component 1 has posterior probability above 0.5, and 0 elsewhere, including NaN values."""
        l0, l1 = self.logv(x)
        return (l1 + np.log(self.weight[1]) > l0 + np.log(self.weight[0])).astype(int)

    def n_classes(self, threshold_D: float = D_THRESHOLD) -> int:
        """Return 2 when Ashman separation exceeds the threshold, otherwise return 1."""
        return 2 if self.D > threshold_D else 1


def fit_mixture(x: np.ndarray) -> TwoComponentMixture:
    """Fit the k = 2 case_classes.decide model, making case f reproducible.

    Parameters
    ----------
    x : numpy.ndarray
        Observations to fit, in the units of the supplied data.

    Returns
    -------
    TwoComponentMixture
        Fitted component parameters and convergence status.
    """
    # The default tolerance is insufficient for EM near the start. With 1e-8,
    # it converges fully.
    gm = GaussianMixture(2, tol=1e-8, max_iter=20000, random_state=0).fit(x.reshape(-1, 1))
    order = np.argsort(gm.means_.ravel())
    mu, sd = gm.means_.ravel()[order], np.sqrt(gm.covariances_.ravel()[order])
    D = ashman_separation(mu, sd)
    return TwoComponentMixture(mu, sd, gm.weights_[order], D, bool(gm.converged_))


def ashman_separation(mu: tuple[float, float], sd: tuple[float, float]) -> float:
    """Return Ashman separation, √2 |μ1 − μ0| / √(σ0² + σ1²)."""
    return float(np.sqrt(2) * abs(mu[1] - mu[0]) / np.sqrt(sd[0] ** 2 + sd[1] ** 2))


def two_classes(x: np.ndarray) -> tuple[np.ndarray, float]:
    """Return component labels and Ashman separation for observations in ``x``."""
    m = fit_mixture(x)
    return m.labels(x), m.D


def class_rule(x: np.ndarray, threshold_D: float = D_THRESHOLD) -> int:
    """Return 2 when mixture Ashman separation exceeds the threshold, otherwise return 1."""
    return fit_mixture(x).n_classes(threshold_D)
