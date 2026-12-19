"""Per-movie maximum-likelihood fit of the bond HMM and posterior decoding (07 § 4, § 5; WP3).

Model (M1 of 07 § 1, with κ = 0: no LPS depletion, c(t) = 1):

- bond chain k = 1…N with up-rate kon·(N − k) and loss rate kloss·k, detachment from k = 1
  (``generator.build_tables``: exact transition and bridge tables, landing start vector, end
  vector with missed frames);
- ladder D(k) = D_anchor/(k + δ), δ by particle type (WP2; pooled value when the type is
  unknown); Gaussian steps with positional noise σ² (``bondkin.hmm``);
- every track has its own mobility scale s, log s ~ N(−v/2, v), v = ln(1 + τ_D²) (E[s] = 1);
- σ² and p_gap fixed at their direct estimates (``bondkin.nuisance``); N fixed per run.

Fit. The objective is the joint (h-)likelihood Σ_tracks [log L_i(θ, s_i) + log prior(s_i)] over
θ = (log kon, log kloss, log D_anchor) and x_i = log s_i, by blocks:

1. x-step: two or three Newton steps per track on log L_i(x) + log prior(x), with the derivatives
   from three forward passes at x, x ± h (all tracks at once);
2. ridge step: the likelihood depends on D_anchor and s only through their product, so moving
   log D_anchor by +c and every x_i by −c changes only the prior; the optimal c is
   mean(x) + v/2, applied exactly. This removes the slow D_anchor ↔ s alternation;
3. θ-step: L-BFGS-B on −Σ log L_i / n_steps with central finite differences, x fixed.

Rounds repeat until θ moves by < 0.2 % and the objective by < 0.05. D_anchor is identified by
the prior mean E[s] = 1 (the same convention as WP2's marginal fit). Errors: observed
information at fixed x (finite-difference Hessian), plus the particle-sampling variance v/T for
log D_anchor. Not modelled here (stated, handled later): rate multipliers per particle (bias
removed with the twin, WP4/WP7), LPS depletion (WP5), the 5-position rule (twin).

Decoding: the posterior of k at every position, averaged over each track's posterior of x by
Gauss–Hermite nodes around x̂ (n_nodes = 1: plug-in x̂); the answer is the posterior mode.

Units: rates 1/s, D µm²/s, σ² µm² per axis, times s.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import logsumexp

from .baseline import balance_rates, baseline_bonds
from .generator import build_tables, expected_first_step_d
from .hmm import accumulate_posterior, track_loglik
from .ladder import ladder
from .prep import MovieSteps

RATE_BOUNDS_PER_S = (1e-6, 5.0)
D_BOUNDS_UM2_S = (1e-4, 50.0)
FD_STEP = 1e-4          # central differences in log θ
X_STEP = 0.04           # three-point derivatives in x = log s
X_MAX_MOVE = 0.3


@dataclass
class MovieFit:
    """Result of :func:`fit_movie`; per-track arrays are in the order of ``steps.track_ids``."""

    set_name: str
    movie_id: str
    n_sites: int
    delta: float
    dt_s: float
    sigma2_um2: float
    p_gap: float
    tau_D: float
    kon_per_s: float
    kloss_per_s: float
    D_anchor_um2_s: float
    se_log_kon: float
    se_log_kloss: float
    se_log_D_anchor: float
    loglik: float               # Σ log L_i at x̂ (natural log)
    objective: float            # loglik + Σ log prior(x̂_i)
    n_tracks: int
    n_steps: int
    init: dict
    rounds: list = field(default_factory=list)
    converged: bool = False
    delta_free: bool = False
    se_delta: float = float("nan")
    n_forward: int = 0
    seconds: float = 0.0
    x_hat: np.ndarray | None = None
    x_sd: np.ndarray | None = None

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("x_hat")
        d.pop("x_sd")
        d["x_hat_mean"] = float(np.mean(self.x_hat))
        d["x_hat_sd"] = float(np.std(self.x_hat))
        return d


class _Movie:
    """Likelihood evaluations for one movie at fixed N, δ, σ², p_gap."""

    def __init__(self, steps: MovieSteps, n_sites: int, delta: float, sigma2: float, p_gap: float):
        self.steps, self.N, self.delta = steps, int(n_sites), float(delta)
        self.sigma2, self.p_gap = float(sigma2), float(p_gap)
        self.d_max = int(steps.dframe.max())
        self.n_forward = 0

    def tables(self, theta: np.ndarray):
        """θ = (log kon, log kloss, log D_anchor[, δ]); δ fixed at self.delta if absent."""
        kon, kloss, D = np.exp(theta[:3])
        delta = float(theta[3]) if len(theta) > 3 else self.delta
        return build_tables(self.N, kon, kloss, ladder(D, self.N, delta), self.steps.dt_s,
                            self.d_max, self.p_gap)

    def ll(self, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
        self.n_forward += 1
        return track_loglik(self.steps, self.tables(theta), np.exp(x), self.sigma2)


def _log_prior(x: np.ndarray, v: float) -> np.ndarray:
    return -0.5 * (x + 0.5 * v) ** 2 / v - 0.5 * np.log(2 * np.pi * v)


def _x_newton(m: _Movie, theta: np.ndarray, x: np.ndarray, v: float, n_iter: int
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Newton steps on each track's log L_i(x) + log prior(x). Returns (x, sd, log L_i(x))."""
    x = x.copy()
    for it in range(n_iter + 1):
        l0 = m.ll(theta, x)
        lp = m.ll(theta, x + X_STEP)
        lm = m.ll(theta, x - X_STEP)
        g1 = (lp - lm) / (2 * X_STEP) - (x + 0.5 * v) / v
        g2 = (lp - 2 * l0 + lm) / X_STEP**2 - 1.0 / v
        if it == n_iter:
            sd = np.where(g2 < 0, 1.0 / np.sqrt(np.abs(g2)), np.sqrt(v))
            return x, np.minimum(sd, np.sqrt(v)), l0
        step = np.where(g2 < 0, -g1 / np.where(g2 < 0, g2, -1.0), np.sign(g1) * 0.1)
        x = x + np.clip(step, -X_MAX_MOVE, X_MAX_MOVE)
    raise AssertionError


def _ridge_marginal(m: _Movie, theta: np.ndarray, x: np.ndarray, sd: np.ndarray, v: float,
                    n_nodes: int = 7) -> float:
    """Ridge shift c that maximises the marginal likelihood Σ_i log ∫ L_i(x) p(x − c) dx.

    Each integral by adaptive Gauss–Hermite around the track's x̂ with its Laplace sd (n_nodes
    forward passes in all); the likelihood values do not depend on c, only the prior does.
    """
    z, w = np.polynomial.hermite_e.hermegauss(n_nodes)
    xs = x[None, :] + sd[None, :] * z[:, None]
    base = np.log(w)[:, None] + 0.5 * z[:, None] ** 2 + np.stack([m.ll(theta, xj) for xj in xs])

    def neg(c):
        return -float(logsumexp(base + _log_prior(xs - c, v), axis=0).sum())

    return float(minimize_scalar(neg, bounds=(-0.5, 0.5), method="bounded",
                                 options={"xatol": 1e-6}).x)


def initial_guess(steps: MovieSteps, n_sites: int, delta: float, sigma2: float, p_gap: float,
                  D_first_um2_s: float, half_window_frames: int, first_step_ratio: float
                  ) -> dict:
    """kon, kloss from the WP1 baseline path (flux balance); D_anchor from the mean first-step D
    and the first-step model with those rates (``generator.expected_first_step_d``)."""
    k, _ = baseline_bonds(steps, n_sites, sigma2, D_first_um2_s / first_step_ratio, delta,
                          half_window_frames)
    bal = balance_rates(steps, k, n_sites)
    kon = float(np.clip(np.nan_to_num(bal.kon_per_s, nan=1e-3), 1e-4, 1.0))
    kloss = float(np.clip(np.nan_to_num(bal.kloss_per_s, nan=1e-3), 1e-4, 1.0))
    ratio = expected_first_step_d(n_sites, kon, kloss, ladder(1.0, n_sites, delta), steps.dt_s,
                                  p_gap)
    D = float(D_first_um2_s / ratio) if D_first_um2_s > 0 else 0.5
    return {"kon_per_s": kon, "kloss_per_s": kloss, "D_anchor_um2_s": D,
            "first_step_ratio_model": float(ratio)}


def fit_movie(steps: MovieSteps, n_sites: int, delta: float, sigma2_um2: float, p_gap: float,
              tau_D: float, init: dict, max_rounds: int = 6, verbose: bool = False,
              ridge: str = "marginal", theta_nodes: int = 3, free_delta: bool = False
              ) -> MovieFit:
    """Maximum (h-)likelihood fit of kon, kloss, D_anchor and the per-track scales (module doc)."""
    t0 = time.perf_counter()
    m = _Movie(steps, n_sites, delta, sigma2_um2, p_gap)
    v = float(np.log1p(tau_D**2))
    theta = np.log([init["kon_per_s"], init["kloss_per_s"], init["D_anchor_um2_s"]])
    if free_delta:  # unsupervised check of the ladder (07 § 15): δ fitted per movie
        theta = np.r_[theta, delta]
    x = np.full(steps.n_tracks, -0.5 * v)
    n_steps = max(steps.n_steps, 1)
    bounds = [tuple(np.log(RATE_BOUNDS_PER_S))] * 2 + [tuple(np.log(D_BOUNDS_UM2_S))]
    if free_delta:
        bounds.append((-0.5, 3.0))
    n_par = len(bounds)
    rounds, converged, prev_obj = [], False, None
    x_sd = np.full(steps.n_tracks, np.sqrt(v))

    zn, wn = np.polynomial.hermite_e.hermegauss(max(theta_nodes, 1))
    lwn = np.log(wn / wn.sum()) + 0.5 * zn**2

    def total(th):
        """Σ_i log ∫ L_i(θ, x) p(x) dx by adaptive Gauss–Hermite around x̂_i (up to a constant);
        theta_nodes = 1: the plug-in log L_i(θ, x̂_i)."""
        if theta_nodes <= 1:
            return m.ll(th, x).sum()
        vals = np.stack([lwn[j] + m.ll(th, x + x_sd * zn[j]) + _log_prior(x + x_sd * zn[j], v)
                         for j in range(zn.size)])
        return float(logsumexp(vals, axis=0).sum())

    def fun(th):
        th = np.clip(th, [b[0] for b in bounds], [b[1] for b in bounds])
        f0 = -total(th) / n_steps
        g = np.empty(n_par)
        for j in range(n_par):
            e = np.zeros(n_par)
            e[j] = FD_STEP
            g[j] = (-total(th + e) + total(th - e)) / n_steps / (2 * FD_STEP)
        return f0, g

    for r in range(max_rounds):
        x, x_sd, _ = _x_newton(m, theta, x, v, n_iter=3 if r == 0 else 2)
        if ridge == "marginal":
            c = _ridge_marginal(m, theta, x, x_sd, v)
        else:  # joint mode: exact in the Gaussian approximation of each track's likelihood
            c = float(np.mean(x) + 0.5 * v)
        theta = theta + np.eye(n_par)[2] * c
        x = x - c
        res = minimize(fun, theta, jac=True, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": 60, "ftol": 1e-12, "gtol": 1e-7})
        dtheta = float(np.max(np.abs(res.x - theta)))
        theta = res.x
        ll = m.ll(theta, x)
        obj = float(ll.sum() + _log_prior(x, v).sum())
        rounds.append({"round": r, "ridge_shift": c, "kon": float(np.exp(theta[0])),
                       "delta": float(theta[3]) if free_delta else float(delta),
                       "kloss": float(np.exp(theta[1])), "D_anchor": float(np.exp(theta[2])),
                       "objective": obj, "max_dlog_theta": dtheta, "lbfgs_iter": int(res.nit),
                       "lbfgs_msg": str(res.message)})
        if verbose:
            print(rounds[-1])
        if prev_obj is not None and abs(obj - prev_obj) < 0.05 and dtheta < 2e-3 and abs(c) < 2e-3:
            converged = True
            break
        prev_obj = obj

    # Laplace errors at fixed x: central-difference Hessian of −Σ log L in log θ
    H = np.zeros((n_par, n_par))
    h = 1e-3
    f = lambda th: -m.ll(th, x).sum()  # noqa: E731
    f0 = f(theta)
    for i in range(n_par):
        for j in range(i, n_par):
            ei, ej = np.eye(n_par)[i] * h, np.eye(n_par)[j] * h
            if i == j:
                H[i, i] = (f(theta + ei) - 2 * f0 + f(theta - ei)) / h**2
            else:
                H[i, j] = H[j, i] = (f(theta + ei + ej) - f(theta + ei - ej) - f(theta - ei + ej)
                                     + f(theta - ei - ej)) / (4 * h * h)
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        se = np.full(n_par, np.nan)
    se_D = float(np.sqrt(se[2] ** 2 + v / steps.n_tracks))

    ll = m.ll(theta, x)
    kon, kloss, D = np.exp(theta[:3])
    return MovieFit(
        set_name=steps.set_name, movie_id=steps.movie_id, n_sites=int(n_sites),
        delta=float(theta[3]) if free_delta else float(delta), delta_free=free_delta,
        se_delta=float(se[3]) if free_delta else float("nan"), dt_s=steps.dt_s,
        sigma2_um2=float(sigma2_um2), p_gap=float(p_gap),
        tau_D=float(tau_D), kon_per_s=float(kon), kloss_per_s=float(kloss),
        D_anchor_um2_s=float(D), se_log_kon=float(se[0]), se_log_kloss=float(se[1]),
        se_log_D_anchor=se_D, loglik=float(ll.sum()),
        objective=float(ll.sum() + _log_prior(x, v).sum()), n_tracks=steps.n_tracks,
        n_steps=steps.n_steps, init=init, rounds=rounds, converged=converged,
        n_forward=m.n_forward, seconds=time.perf_counter() - t0, x_hat=x, x_sd=x_sd)


def posterior_movie(steps: MovieSteps, fit: MovieFit, n_nodes: int = 5) -> np.ndarray:
    """Posterior P(k | track) at every position (sorted order), shape (n_positions, N), column
    j for k = j + 1, averaged over each track's posterior of x = log s by Gauss–Hermite nodes."""
    m = _Movie(steps, fit.n_sites, fit.delta, fit.sigma2_um2, fit.p_gap)
    theta = np.log([fit.kon_per_s, fit.kloss_per_s, fit.D_anchor_um2_s])
    T = m.tables(theta)
    v = float(np.log1p(fit.tau_D**2))
    gamma = np.zeros((steps.n_positions, fit.n_sites))
    if n_nodes <= 1:
        accumulate_posterior(steps, T, np.exp(fit.x_hat), np.ones(steps.n_tracks),
                             fit.sigma2_um2, gamma)
    else:
        z, w = np.polynomial.hermite_e.hermegauss(n_nodes)
        lw = np.empty((n_nodes, steps.n_tracks))
        for j in range(n_nodes):
            xj = fit.x_hat + fit.x_sd * z[j]
            ll = track_loglik(steps, T, np.exp(xj), fit.sigma2_um2)
            lw[j] = np.log(w[j]) + ll + _log_prior(xj, v) + 0.5 * z[j] ** 2
        lw -= lw.max(0)
        pw = np.exp(lw)
        pw /= pw.sum(0)
        for j in range(n_nodes):
            accumulate_posterior(steps, T, np.exp(fit.x_hat + fit.x_sd * z[j]), pw[j],
                                 fit.sigma2_um2, gamma)
    return gamma


def decode_movie(steps: MovieSteps, fit: MovieFit, n_nodes: int = 5
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Summary of :func:`posterior_movie` per position (sorted order): (mode k, its
    probability, posterior mean k)."""
    gamma = posterior_movie(steps, fit, n_nodes)
    mode = gamma.argmax(1)
    p_mode = gamma[np.arange(gamma.shape[0]), mode]
    k_mean = gamma @ np.arange(1, fit.n_sites + 1)
    return (mode + 1).astype(np.int64), p_mode, k_mean


def fit_at(steps: MovieSteps, n_sites: int, delta: float, sigma2_um2: float, p_gap: float,
           tau_D: float, kon_per_s: float, kloss_per_s: float, D_anchor_um2_s: float) -> MovieFit:
    """Per-track scales at fixed movie parameters (x-step only): for decoding with known
    parameters (the Bayes ceiling of 07 § 12). Errors of θ are not computed (NaN)."""
    t0 = time.perf_counter()
    m = _Movie(steps, n_sites, delta, sigma2_um2, p_gap)
    v = float(np.log1p(tau_D**2))
    theta = np.log([kon_per_s, kloss_per_s, D_anchor_um2_s])
    x, x_sd, ll = _x_newton(m, theta, np.full(steps.n_tracks, -0.5 * v), v, n_iter=4)
    return MovieFit(
        set_name=steps.set_name, movie_id=steps.movie_id, n_sites=int(n_sites),
        delta=float(delta), dt_s=steps.dt_s, sigma2_um2=float(sigma2_um2), p_gap=float(p_gap),
        tau_D=float(tau_D), kon_per_s=float(kon_per_s), kloss_per_s=float(kloss_per_s),
        D_anchor_um2_s=float(D_anchor_um2_s), se_log_kon=float("nan"),
        se_log_kloss=float("nan"), se_log_D_anchor=float("nan"), loglik=float(ll.sum()),
        objective=float(ll.sum() + _log_prior(x, v).sum()), n_tracks=steps.n_tracks,
        n_steps=steps.n_steps, init={}, converged=True, n_forward=m.n_forward,
        seconds=time.perf_counter() - t0, x_hat=x, x_sd=x_sd)
