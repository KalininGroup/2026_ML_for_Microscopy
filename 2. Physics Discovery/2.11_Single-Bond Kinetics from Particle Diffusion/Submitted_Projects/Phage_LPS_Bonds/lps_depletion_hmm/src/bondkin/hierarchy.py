"""Hierarchy over movies for the share of cleavage f = kdig/kloss (07 § 7 item 3; WP7).

Per movie m, the binding-clock profile ℓ_m(c_end) (WP5) becomes a likelihood of f through

    c_end = 1 − f · kloss_m · A_m(T) / (L_ref · rel_lps_conc_m)

integrated over the L_ref posterior (calibration × population bound, WP5) movie by movie:

    M_m(f) = Σ_L w(L) exp ℓ_m(c_end(f, L))          (``movie_f_loglik``)

(each movie integrates over L on its own: conservative, it ignores that L_ref is shared).

Prior of f in condition class g (classes known in data/, probabilities in test/, WP6):

    z_g ∈ {0, 1}, P(z_g = 1) = π           does the class cleave at all?
    f_m = 0                                  if z_g = 0
    f_m = 0 with probability ε, else
    logit f_m ~ Normal(μ_g, τ²)              if z_g = 1 (ε: a movie without cleavage
                                             inside a class that cleaves)
    μ_g ~ Normal(μ0, s_μ²)                   partial pooling of the class centres

Empirical Bayes: (π, μ0, s_μ, τ, ε) maximise the marginal likelihood of the movies in the fit,
with μ_g and z_g integrated out on grids (``fit_hyper``; no MCMC). Then each movie's posterior
of f (``movie_posterior``) mixes its classes' posteriors computed without the movie itself
(the leave-one-out cavity, so that its profile is not counted twice; a test movie's class
responsibilities are updated by its own profile) and multiplies its own M_m(f). A movie with a sharp ℓ_m is not
moved by its class (rule 7 of CLAUDE.md): the class enters only as a prior on f.

The logit-normal is discretised as cell masses on ``F_GRID`` (f = 0 is the spike alone).
Natural-log likelihoods throughout; f is dimensionless; kloss 1/s; A bond·s.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.special import logsumexp, ndtr

F_GRID = np.round(np.arange(0.0, 1.00001, 0.005), 4)
MU_GRID = np.linspace(-4.0, 4.0, 81)
TAU_GRID = np.array([0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0])
PI_GRID = np.array([0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99])
MU0_GRID = np.linspace(-2.0, 2.0, 41)
SMU_GRID = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0])
EPS_GRID = np.array([0.0, 0.01, 0.03, 0.1, 0.2, 0.3])


def movie_f_loglik(profile_at, kloss: float, A: float, rel: float, L: np.ndarray,
                   wL: np.ndarray) -> np.ndarray:
    """log M_m(f) on F_GRID (natural log, max 0): ``profile_at(c)`` returns ℓ_m(c) − max ℓ_m
    (−inf where c is off the grid); L (bonds) with normalised weights wL."""
    c = 1.0 - F_GRID[None, :] * kloss * A / (L[:, None] * rel)
    lf = profile_at(c.ravel()).reshape(c.shape)
    out = logsumexp(lf + np.log(wL)[:, None], axis=0)
    return out - out.max()


def logitnormal_masses(mu: float, tau: float) -> np.ndarray:
    """Masses of logit f ~ N(μ, τ²) on the cells of F_GRID[1:] (f = 0 gets none)."""
    edges = np.r_[0.0, 0.5 * (F_GRID[1:-1] + F_GRID[2:]), 1.0]   # cells of F_GRID[1:]
    with np.errstate(divide="ignore"):
        z = (np.log(edges) - np.log1p(-edges) - mu) / tau
    cdf = ndtr(z)
    m = np.diff(cdf)
    return np.r_[0.0, m / m.sum()]


@dataclass
class Hyper:
    pi: float
    mu0: float
    s_mu: float
    tau: float
    eps: float
    loglik: float


def prior_masses(tau: float, eps: float) -> np.ndarray:
    """(μ, f) masses of the prior of f in a cleaving class: ε at f = 0, (1 − ε) logit-normal."""
    P = (1.0 - eps) * np.stack([logitnormal_masses(mu, tau) for mu in MU_GRID])
    P[:, 0] += eps
    return P


def class_terms(logM: np.ndarray, R: np.ndarray, tau: float, eps: float) -> dict:
    """S0_g = Σ_m R_mg log M_m(0), S1_g(μ) = Σ_m R_mg L1_mg(μ) with
    L1_mg(μ) = log Σ_f P(f|μ, τ, ε) M_mg(f), and L1 itself (for leave-one-out cavities).
    logM: (movies, classes, f) natural log; R: (movies, classes) membership weights."""
    with np.errstate(divide="ignore"):
        lP = np.log(prior_masses(tau, eps))
    L1 = logsumexp(lP[None, None, :, :] + logM[:, :, None, :], axis=-1)    # (m, g, μ)
    return {"S0": np.einsum("mg,mg->g", R, logM[:, :, 0]),
            "S1": np.einsum("mg,mgu->gu", R, L1), "L1": L1, "logM0": logM[:, :, 0]}


def _log_normal_grid(mu0: float, s: float) -> np.ndarray:
    lw = -0.5 * ((MU_GRID - mu0) / s) ** 2
    return lw - logsumexp(lw)


def fit_hyper(logM: np.ndarray, R: np.ndarray) -> tuple[Hyper, dict]:
    """Empirical Bayes over the hyper-grid (π, μ0, s_μ, τ, ε). Returns the maximum and the class
    terms at its (τ, ε)."""
    best = None
    for tau, eps in itertools.product(TAU_GRID, EPS_GRID):
        t = class_terms(logM, R, tau, eps)
        for mu0, s in itertools.product(MU0_GRID, SMU_GRID):
            e1 = logsumexp(t["S1"] + _log_normal_grid(mu0, s)[None, :], axis=1)   # (g,)
            ll = np.logaddexp(np.log1p(-PI_GRID)[:, None] + t["S0"][None, :],
                              np.log(PI_GRID)[:, None] + e1[None, :]).sum(1)
            j = int(np.argmax(ll))
            if best is None or ll[j] > best.loglik:
                best = Hyper(pi=float(PI_GRID[j]), mu0=float(mu0), s_mu=float(s),
                             tau=float(tau), eps=float(eps), loglik=float(ll[j]))
    return best, class_terms(logM, R, best.tau, best.eps)


def class_posteriors(h: Hyper, terms: dict, leave_out: int | None = None,
                     R: np.ndarray | None = None) -> dict:
    """Per class: P(z_g = 0 | data) and the posterior weights of μ_g on MU_GRID given z_g = 1.
    With ``leave_out`` = i (and the membership matrix R of the fit), movie i's own evidence is
    removed first (the cavity), so that its posterior does not count its profile twice."""
    S0, S1 = terms["S0"].copy(), terms["S1"].copy()
    if leave_out is not None:
        S0 = S0 - R[leave_out] * terms["logM0"][leave_out]
        S1 = S1 - R[leave_out][:, None] * terms["L1"][leave_out]
    lmu = S1 + _log_normal_grid(h.mu0, h.s_mu)[None, :]
    e1 = logsumexp(lmu, axis=1)
    lz0 = np.log1p(-h.pi) + S0
    lz1 = np.log(h.pi) + e1
    p0 = np.exp(lz0 - np.logaddexp(lz0, lz1))
    wmu = np.exp(lmu - e1[:, None])
    return {"p_zero": p0, "w_mu": wmu,
            "log_bf_zero": lz0 - lz1 - np.log1p(-h.pi) + np.log(h.pi)}


def class_prior_f(h: Hyper, post: dict) -> np.ndarray:
    """Prior of f on F_GRID for a movie of each class (classes × f), from class posteriors."""
    cont = post["w_mu"] @ prior_masses(h.tau, h.eps)
    pri = (1 - post["p_zero"])[:, None] * cont
    pri[:, 0] += post["p_zero"]
    return pri


def movie_posterior(logM_m: np.ndarray, r_m: np.ndarray, prior_g: np.ndarray
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Posterior of f for one movie: logM_m (classes × f), class prior r_m (classes), class
    priors of f (classes × f; the cavity for a movie in the fit). Returns (posterior on F_GRID,
    updated class responsibilities)."""
    with np.errstate(divide="ignore"):
        lj = np.log(np.maximum(r_m, 0))[:, None] + np.log(prior_g) + logM_m   # (g, f)
    lev = logsumexp(lj, axis=1)
    resp = np.exp(lev - logsumexp(lev))
    post = np.exp(lj - logsumexp(lj)).sum(0)
    return post / post.sum(), resp
