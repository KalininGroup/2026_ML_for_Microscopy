"""Particle-to-particle spread of the bond rates, measured with the true bond path (WP2 item 4).

Model (07 § 1 item 2, § 4). Particle i has multipliers u_i (binding) and v_i (loss) with mean 1
and sd τ. Given u_i, its up-steps form a counting process with intensity kon(t)·u_i·(N − k), so
the likelihood of its path in u_i is u_i^n e^{−u_i μ} with n its up-steps and μ = Σ kon(t)(N − k)Δt
its expected count at u = 1. This holds although the exposure itself depends on the path (the
standard counting-process likelihood), so a gamma prior on u gives the negative binomial and a
uniform prior gives a difference of regularised incomplete gamma functions. The same for losses
with kloss·v_i·k (a detached track adds its last bonds as losses, with half a frame of exposure).

kon(t) is pooled per 600-s bin of the movie (absorbs the LPS depletion c(t)); kloss is pooled
over the movie (the loss rate per bond is flat in time and in k with the true path: [M] P1).

Biases: changes inside a frame are missed (counts slightly low, absorbed by the fitted overall
multiplier m); the 5-position rule removes short-lived particles (fast losers), which narrows
the apparent spread of v slightly. Units: rates 1/s, exposures s.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammainc, gammaln

from .prep import MovieSteps

BIN_S = 600.0


def track_rate_stats(steps: MovieSteps, k: np.ndarray, n_sites: int, bin_s: float = BIN_S
                     ) -> pd.DataFrame:
    """Per track: up-steps, expected up-steps at u = 1, losses, expected losses at v = 1."""
    k = np.asarray(k, np.int64)
    N = int(n_sites)
    i = np.flatnonzero(steps.is_step)
    ka, kb = k[i - 1], k[i]
    dt = steps.dt_step_s[i]
    kbar = 0.5 * (ka + kb)
    tr = steps.track_index[i]
    n_bins = int(np.ceil(steps.n_frames * steps.dt_s / bin_s))
    tb = np.minimum((steps.frame[i - 1] * steps.dt_s // bin_s).astype(int), n_bins - 1)
    ups = np.maximum(kb - ka, 0).astype(float)
    losses = np.maximum(ka - kb, 0).astype(float)
    free = (N - kbar) * dt
    bond = kbar * dt
    # detachment of tracks that end before the movie does
    last = steps.track_start[1:] - 1
    det = np.flatnonzero(~steps.censored)
    k_last = k[last[det]].astype(float)
    half = 0.5 * steps.dt_s
    tb_last = np.minimum((steps.frame[last[det]] * steps.dt_s // bin_s).astype(int), n_bins - 1)

    T = steps.n_tracks
    n_up = np.bincount(tr, weights=ups, minlength=T)
    n_loss = np.bincount(tr, weights=losses, minlength=T) + np.bincount(det, weights=k_last, minlength=T)
    free_tb = np.zeros((T, n_bins))
    np.add.at(free_tb, (tr, tb), free)
    np.add.at(free_tb, (det, tb_last), (N - k_last) * half)
    bond_t = np.bincount(tr, weights=bond, minlength=T) + np.bincount(det, weights=k_last * half, minlength=T)
    ups_b = np.bincount(tb, weights=ups, minlength=n_bins)
    kon_b = ups_b / np.maximum(free_tb.sum(0), 1e-12)
    kloss = n_loss.sum() / bond_t.sum()
    return pd.DataFrame({
        "track_id": steps.track_ids, "n_pos": steps.n_pos, "first_frame": steps.first_frame,
        "n_up": n_up, "mu_up": free_tb @ kon_b, "n_loss": n_loss, "mu_loss": kloss * bond_t,
        "free_site_time_s": free_tb.sum(1), "bond_time_s": bond_t,
    })


def _loglik(n: np.ndarray, mu: np.ndarray, tau: float, prior: str) -> np.ndarray:
    if prior == "poisson":
        return n * np.log(mu) - mu - gammaln(n + 1)
    if prior == "gamma":
        r = 1.0 / tau**2
        return (gammaln(n + r) - gammaln(r) - gammaln(n + 1)
                + r * np.log(r / (r + mu)) + n * np.log(mu / (r + mu)))
    if prior == "uniform":
        a = np.sqrt(3.0) * tau
        p = gammainc(n + 1, (1 + a) * mu) - gammainc(n + 1, (1 - a) * mu)
        return np.log(np.maximum(p, 1e-300)) - np.log(2 * a * mu)
    raise ValueError(prior)


@dataclass(frozen=True)
class SpreadFit:
    prior: str
    tau: float
    multiplier: float
    loglik: float
    n_tracks: int
    events: float


def fit_spread(n: np.ndarray, mu: np.ndarray, prior: str, weights: np.ndarray | None = None
               ) -> SpreadFit:
    """Maximum likelihood of (τ, overall multiplier m) for counts n with expectations m·u·μ."""
    ok = mu > 0
    n, mu = np.asarray(n, float)[ok], np.asarray(mu, float)[ok]
    w = np.ones_like(n) if weights is None else np.asarray(weights, float)[ok]
    if prior == "poisson":
        m = float((w @ n) / (w @ mu))
        return SpreadFit(prior, 0.0, m, float(w @ _loglik(n, m * mu, 0.0, "poisson")),
                         int(ok.sum()), float(w @ n))
    hi = np.log(0.57) if prior == "uniform" else np.log(3.0)

    def nll(theta):
        return -float(w @ _loglik(n, np.exp(theta[1]) * mu, float(np.exp(theta[0])), prior))

    best = None
    for t0 in (0.05, 0.15, 0.3):
        res = minimize(nll, [np.log(t0), 0.0], method="L-BFGS-B",
                       bounds=[(np.log(1e-3), hi), (np.log(0.2), np.log(5.0))])
        if best is None or res.fun < best.fun:
            best = res
    return SpreadFit(prior, float(np.exp(best.x[0])), float(np.exp(best.x[1])), -float(best.fun),
                     int(ok.sum()), float(w @ n))


def posterior_mean_gamma(n: np.ndarray, mu: np.ndarray, tau: float, m: float = 1.0) -> np.ndarray:
    """E[u | n] under the gamma prior (mean 1, sd τ): (r + n) / (r + m μ)."""
    r = 1.0 / tau**2
    return (r + n) / (r + m * mu)
