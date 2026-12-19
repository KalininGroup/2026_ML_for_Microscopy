"""Emission law fitted with the true bond counts (WP2): the likelihood of every step given k at
both of its ends, with each particle's mobility scale marginalised.

Model (07 § 1 items 3–8, § 3.3, § 4). For a step of track i that joins positions with true bond
counts k_a and k_b over Δt = Δframe · dt_s, each axis displacement is Gaussian with variance

    v = s_i · (2 D̄ Δt + 2σ²),   D̄ = D(k_a) if k_a = k_b,   (D(k_a) + D(k_b)) / 2 if |k_a − k_b| = 1

where D(k) follows a ladder law (:mod:`bondkin.ladder`), σ² is the movie's positional noise per
axis (lag-1 estimate, :mod:`bondkin.nuisance`, held fixed) and s_i is the particle's mobility
scale, drawn from a prior with E[s] = 1 and sd τ:

    none        s = 1
    lognormal   log s ~ N(−σ_l²/2, σ_l²),  σ_l² = log(1 + τ²)
    gamma       shape 1/τ², scale τ²
    uniform     U(1 − √3 τ, 1 + √3 τ)

Approximations, each small at dt = 1 s and checked or named in 07 § 15:
- the noise term is scaled by s together with the diffusion term (σ² is 0.1–1 % of the step
  variance in the examples), which makes a track's likelihood depend on the data only through
  per-type step counts and sums of r²;
- a step with one change of k uses the mean of the two levels (the change is uniform in time);
  steps with |k_b − k_a| ≥ 2 are left out and counted;
- excursions inside a step (k leaves and returns between frames) and the anti-correlation of
  successive steps caused by noise are ignored.

Integration over s: a grid in log s on [−1.2, 1.2] with spacing 0.0025 (961 points); a track of
3,600 steps has a posterior sd of log s near 0.017, i.e. about seven grid points per sd.

Units: D in µm²/s, σ² in µm², Δt in s, r² in µm².
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

from .ladder import LadderLaw
from .prep import MovieSteps

LOG_S_GRID = np.linspace(-1.2, 1.2, 961)
_H = LOG_S_GRID[1] - LOG_S_GRID[0]
PRIORS = ("none", "lognormal", "gamma", "uniform")
TAU_BOUNDS = (0.005, 0.55)  # sd of s; the uniform prior needs √3 τ < 1


@dataclass
class TypeTable:
    """Per-track sufficient statistics of the steps of one movie, grouped by type
    (k_a, k_b, Δframe[, time bin]). ``counts`` and ``sums_r2`` have shape (n_tracks, n_types).
    ``t_rel_h`` is the time of each type's bin centre relative to the middle of the movie (h);
    0 when the table has no time bins."""

    movie_id: str
    n_sites: int
    dt_s: float
    sigma2_um2: float
    ka: np.ndarray
    kb: np.ndarray
    dframe: np.ndarray
    counts: np.ndarray
    sums_r2: np.ndarray
    track_ids: np.ndarray
    track_n_pos: np.ndarray
    track_first_frame: np.ndarray
    n_steps_used: int
    n_steps_excluded: int
    t_rel_h: np.ndarray | None = None

    @property
    def n_tracks(self) -> int:
        return int(self.counts.shape[0])

    def mean_level_d(self, levels: np.ndarray) -> np.ndarray:
        """D̄ per type (µm²/s) for ladder levels D(1…N)."""
        return 0.5 * (levels[self.ka - 1] + levels[self.kb - 1])

    def unit_variance(self, levels: np.ndarray, drift_per_h: float = 0.0) -> np.ndarray:
        """u per type: per-axis variance at s = 1 (µm²). With ``drift_per_h`` = β the mobility is
        multiplied by (1 + β·t_rel) (t_rel in h from the middle of the movie)."""
        f = 1.0
        if drift_per_h and self.t_rel_h is not None:
            f = 1.0 + drift_per_h * self.t_rel_h
        return 2.0 * self.mean_level_d(levels) * f * self.dframe * self.dt_s + 2.0 * self.sigma2_um2


def type_table(steps: MovieSteps, k: np.ndarray, n_sites: int, sigma2_um2: float,
               time_bin_s: float | None = None) -> TypeTable:
    """Group the steps of a movie by (k_a, k_b, Δframe) per track, given a bond path k.

    With ``time_bin_s`` the type also carries the time bin of the step's start (for a drift fit).
    """
    k = np.asarray(k, np.int64)
    i = np.flatnonzero(steps.is_step)
    ka, kb, df = k[i - 1], k[i], steps.dframe[i]
    ok = np.abs(kb - ka) <= 1
    i, ka, kb, df = i[ok], ka[ok], kb[ok], df[ok]
    cols = [ka, kb, df]
    if time_bin_s:
        cols.append((steps.frame[i - 1] * steps.dt_s // time_bin_s).astype(np.int64))
    trip = np.stack(cols, axis=1)
    types, code = np.unique(trip, axis=0, return_inverse=True)
    n_t = types.shape[0]
    tr = steps.track_index[i]
    flat = tr * n_t + code.ravel()
    size = steps.n_tracks * n_t
    counts = np.bincount(flat, minlength=size).reshape(steps.n_tracks, n_t).astype(float)
    sums = np.bincount(flat, weights=steps.r2_um2[i], minlength=size).reshape(steps.n_tracks, n_t)
    keep = counts.sum(1) > 0
    t_rel = None
    if time_bin_s:
        t_rel = ((types[:, 3] + 0.5) * time_bin_s - 0.5 * steps.n_frames * steps.dt_s) / 3600.0
    return TypeTable(
        movie_id=steps.movie_id, n_sites=int(n_sites), dt_s=steps.dt_s,
        sigma2_um2=float(sigma2_um2), ka=types[:, 0], kb=types[:, 1], dframe=types[:, 2],
        counts=counts[keep], sums_r2=sums[keep], track_ids=steps.track_ids[keep],
        track_n_pos=steps.n_pos[keep], track_first_frame=steps.first_frame[keep],
        n_steps_used=int(ok.sum()), n_steps_excluded=int((~ok).sum()), t_rel_h=t_rel,
    )


# ---------------------------------------------------------------------------------------------
# Scale priors and the per-track marginal likelihood
# ---------------------------------------------------------------------------------------------

def log_prior_weights(prior: str, tau: float, x: np.ndarray = LOG_S_GRID) -> np.ndarray:
    """log of (prior density of x = log s) · grid spacing, i.e. quadrature log-weights."""
    s = np.exp(x)
    if prior == "lognormal":
        v = np.log1p(tau * tau)
        lp = -0.5 * (x + 0.5 * v) ** 2 / v - 0.5 * np.log(2 * np.pi * v)
    elif prior == "gamma":
        a = 1.0 / (tau * tau)
        # density of s: s^(a-1) e^(-a s) a^a / Γ(a); density of x = log s adds a factor s
        lp = a * np.log(a) - gammaln(a) + a * x - a * s
    elif prior == "uniform":
        # exact prior mass of each grid cell [x − h/2, x + h/2]: the density has sharp edges
        half = np.sqrt(3.0) * tau
        lo = np.maximum(np.exp(x - _H / 2), 1.0 - half)
        hi = np.minimum(np.exp(x + _H / 2), 1.0 + half)
        mass = np.clip(hi - lo, 0.0, None) / (2.0 * half)
        with np.errstate(divide="ignore"):
            return np.log(mass)
    else:
        raise ValueError(f"no grid for prior {prior!r}")
    return lp + np.log(_H)


def track_components(table: TypeTable, levels: np.ndarray, drift_per_h: float = 0.0
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(C, A, B) per track: ℓ_i(s) = −C_i log s − A_i − B_i / s.

    C = number of steps, A = Σ c log(2π u), B = Σ r² / (2u), u per type at s = 1.
    """
    u = table.unit_variance(levels, drift_per_h)
    if np.any(u <= 0):
        raise ValueError("non-positive variance")
    C = table.counts.sum(1)
    A = table.counts @ np.log(2.0 * np.pi * u)
    B = table.sums_r2 @ (0.5 / u)
    return C, A, B


def track_loglik(C: np.ndarray, A: np.ndarray, B: np.ndarray, prior: str, tau: float | None
                 ) -> np.ndarray:
    """Per-track log-likelihood, marginal over the scale s under the prior."""
    if prior == "none":
        return -A - B
    lw = log_prior_weights(prior, float(tau))
    finite = np.isfinite(lw)
    x = LOG_S_GRID[finite]
    ell = -np.outer(C, x) - A[:, None] - np.outer(B, np.exp(-x)) + lw[finite][None, :]
    return logsumexp(ell, axis=1)


def scale_posterior(C: np.ndarray, A: np.ndarray, B: np.ndarray, prior: str, tau: float | None
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Per-track posterior mean and sd of s (prior 'none' returns the MLE B/C and its sd)."""
    if prior == "none":
        s = B / C
        return s, s / np.sqrt(C)
    lw = log_prior_weights(prior, float(tau))
    finite = np.isfinite(lw)
    x = LOG_S_GRID[finite]
    ell = -np.outer(C, x) - A[:, None] - np.outer(B, np.exp(-x)) + lw[finite][None, :]
    w = np.exp(ell - ell.max(1, keepdims=True))
    w /= w.sum(1, keepdims=True)
    s = np.exp(x)
    m = w @ s
    sd = np.sqrt(np.maximum(w @ s**2 - m**2, 0.0))
    return m, sd


# ---------------------------------------------------------------------------------------------
# Fitting: D scale per movie; ladder shape and τ shared by the movies of one fit
# ---------------------------------------------------------------------------------------------

@dataclass
class EmissionFit:
    law: str
    prior: str
    movies: list[str]
    loglik: float
    n_params: int
    n_steps: int
    D_scale: dict[str, float]
    shape: dict[str, float]
    tau: float | None
    levels: dict[str, list[float]]
    converged: bool
    message: str = ""
    per_movie_loglik: dict[str, float] = field(default_factory=dict)
    drift_per_h: dict[str, float] = field(default_factory=dict)

    @property
    def aic(self) -> float:
        return 2.0 * self.n_params - 2.0 * self.loglik

    def D1(self, movie: str) -> float:
        return self.levels[movie][0]


def _initial_d1(table: TypeTable) -> float:
    """Moment estimate of D(1) (µm²/s) from steps that stay at k = 1."""
    sel = (table.ka == 1) & (table.kb == 1)
    if not sel.any():
        sel = table.ka == table.kb
    n = table.counts[:, sel].sum(0)
    r2 = table.sums_r2[:, sel].sum(0)
    dt = table.dframe[sel] * table.dt_s
    return max(float((r2.sum() - 4 * table.sigma2_um2 * n.sum()) / (4 * (n * dt).sum())), 1e-3)


def fit_emission(tables: list[TypeTable], law: LadderLaw, prior: str,
                 weights: list[np.ndarray] | None = None, fixed_shape: np.ndarray | None = None,
                 x0: np.ndarray | None = None, drift: bool = False) -> EmissionFit:
    """Maximum (marginal) likelihood fit of a ladder law to one or several movies.

    Free parameters: log D_scale per movie (the scale at the middle of the movie when ``drift``);
    the law's shape parameters (shared, unless ``fixed_shape`` is given); with ``drift`` a linear
    time trend β per movie (tables built with time bins); log τ (shared) unless
    ``prior == 'none'``. ``weights`` are per-track multiplicities (bootstrap), one per table.
    """
    n_m = len(tables)
    n_sh = 0 if fixed_shape is not None else len(law.shape_names)
    n_dr = n_m if drift else 0
    if drift and any(t.t_rel_h is None for t in tables):
        raise ValueError("drift needs tables built with time_bin_s")
    has_tau = prior != "none"
    w = weights if weights is not None else [np.ones(t.n_tracks) for t in tables]

    if x0 is None:
        d1 = np.array([_initial_d1(t) for t in tables])
        sh0 = np.asarray(law.shape_init if fixed_shape is None else fixed_shape, float)
        # convert the D(1) estimate to the law's scale parameter
        g1 = np.array([law.levels(1.0, sh0, t.n_sites)[0] for t in tables])
        x0 = np.concatenate([np.log(d1 / g1), sh0[:n_sh] if n_sh else [], np.zeros(n_dr),
                             [np.log(0.13)] if has_tau else []])
    bounds = ([(np.log(1e-3), np.log(20.0))] * n_m + list(law.shape_bounds[:n_sh])
              + [(-1.0, 1.0)] * n_dr + ([tuple(np.log(TAU_BOUNDS))] if has_tau else []))

    def unpack(theta):
        logd = theta[:n_m]
        shape = np.asarray(fixed_shape, float) if fixed_shape is not None else theta[n_m:n_m + n_sh]
        beta = theta[n_m + n_sh:n_m + n_sh + n_dr] if n_dr else np.zeros(n_m)
        tau = float(np.exp(theta[-1])) if has_tau else None
        return logd, shape, beta, tau

    def per_movie(theta):
        logd, shape, beta, tau = unpack(theta)
        out = []
        for j, t in enumerate(tables):
            lev = law.levels(float(np.exp(logd[j])), shape, t.n_sites)
            if np.any(~np.isfinite(lev)) or np.any(lev <= 0):
                return None
            C, A, B = track_components(t, lev, float(beta[j]))
            out.append(float(w[j] @ track_loglik(C, A, B, prior, tau)))
        return out

    def nll(theta):
        v = per_movie(theta)
        return 1e30 if v is None else -sum(v)

    res = minimize(nll, np.asarray(x0, float), method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-7})
    logd, shape, beta, tau = unpack(res.x)
    pm = per_movie(res.x)
    shape_d = {} if fixed_shape is not None else dict(zip(law.shape_names, map(float, shape)))
    return EmissionFit(
        law=law.name, prior=prior, movies=[t.movie_id for t in tables],
        loglik=-float(res.fun), n_params=len(res.x), n_steps=sum(t.n_steps_used for t in tables),
        D_scale={t.movie_id: float(np.exp(logd[j])) for j, t in enumerate(tables)},
        shape=shape_d, tau=tau,
        levels={t.movie_id: law.levels(float(np.exp(logd[j])), shape, t.n_sites).tolist()
                for j, t in enumerate(tables)},
        converged=bool(res.success), message=str(res.message),
        per_movie_loglik={t.movie_id: v for t, v in zip(tables, pm or [])},
        drift_per_h={t.movie_id: float(beta[j]) for j, t in enumerate(tables)} if drift else {},
    )


def bootstrap_weights(n_tracks: int, rng: np.random.Generator) -> np.ndarray:
    """Track multiplicities of one bootstrap resample (with replacement)."""
    return np.bincount(rng.integers(0, n_tracks, n_tracks), minlength=n_tracks).astype(float)
