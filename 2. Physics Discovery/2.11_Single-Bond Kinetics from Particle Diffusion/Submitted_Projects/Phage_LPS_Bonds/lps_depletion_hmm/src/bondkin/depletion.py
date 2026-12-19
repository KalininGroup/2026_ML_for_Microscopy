"""LPS depletion: bond load, c(t), and the two clocks that measure it (07 § 6; WP5).

Model (M1 items 9 and 10 of 07 § 1). Every bond is cleaved at rate kdig; a cleaved LPS is used
up, so the relative LPS concentration falls as

    c(t) = 1 − κ A(t),   A(t) = ∫₀ᵗ B_all(u) du,   κ = kdig / L0   (closure, 07 § 6.1)

with B_all(t) the number of bonds held by all particles on the surface (labelled or not) and
L0 = L_ref · rel_lps_conc the initial LPS inventory. A(t) is estimated from the posterior mean
bond count of every visible track (missing frames inside a track filled by linear
interpolation), divided by the label fraction; tracks removed by the 5-position rule are
ignored (≤ 4 frames, mostly at k = 1). A(t) is computed once, at κ = 0 (the plan's working
assumption: it barely depends on κ; checked in WP5 on the twin).

Two clocks share κ:

- **binding clock**: the up-rate per free site is kon·c(t). The movie is cut into ``n_bins``
  equal time bins, c is evaluated at each bin's mid-time, and every HMM step uses the tables of
  the bin of its mid-time (start vector: bin of the landing; end vector: bin just after the
  last position). ``profile_binding`` re-maximises the movie likelihood over (kon, kloss
  [, D_anchor]) on a grid of κ, with the per-track mobility scales held at their κ = 0 fit and
  integrated over by Gauss–Hermite nodes (as in ``fit.fit_movie``'s θ-step), and each track's
  binding multiplier u (M1 item 2) integrated over its lognormal prior — needed, see
  ``profile_binding``;
- **landing clock**: landings form a Poisson process of rate ∝ c(t):
  ℓ_land(κ) = Σ_i log c(T_i) − n log ∫₀^T_end c dt (``landing_loglik``), with T_i the frame
  interval before the first position and the last ``end_margin`` frames excluded (a particle
  landing there cannot make a 5-position track).

κ is reported through c_end = c(T) = 1 − κ A(T), the LPS left at the end of the movie.
Units: time s, A bond·s, κ 1/(bond·s), rates 1/s.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp

from .fit import D_BOUNDS_UM2_S, FD_STEP, RATE_BOUNDS_PER_S, _log_prior, _Movie, _x_newton
from .generator import build_leveled_tables
from .hmm import StepLevels, track_loglik
from .ladder import ladder
from .prep import MovieSteps

C_MIN = 0.02            # floor of c(t) (a fully depleted surface is not reachable in one hour)
N_BINS = 24             # time bins of the binding clock (150 s in a 1-h movie)
END_MARGIN_FRAMES = 10  # landings closer than this to the movie end are not used


# ---------------------------------------------------------------------------------------------
# Bond load and time bins
# ---------------------------------------------------------------------------------------------

@dataclass
class BondLoad:
    """Bonds held by all particles per frame and their running integral.

    ``B_all[f]``: bonds at frame f (labelled tracks / label_fraction); ``A_end_s[f]``: ∫ B_all dt
    from 0 to the end of frame f (bond·s).
    """

    dt_s: float
    n_frames: int
    label_fraction: float
    B_all: np.ndarray
    A_end_s: np.ndarray

    @property
    def A_total(self) -> float:
        return float(self.A_end_s[-1])

    def A_at(self, t_s: np.ndarray) -> np.ndarray:
        """A(t) by linear interpolation (bond·s); A(0) = 0."""
        tt = np.r_[0.0, (np.arange(self.n_frames) + 1.0) * self.dt_s]
        return np.interp(t_s, tt, np.r_[0.0, self.A_end_s])


def bond_load(steps: MovieSteps, k_mean: np.ndarray) -> BondLoad:
    """Bond load from the posterior mean k at every position (sorted order of ``steps``)."""
    nf, dt = int(steps.n_frames), float(steps.dt_s)
    k = np.asarray(k_mean, float)
    diff = np.zeros(nf + 1)
    np.add.at(diff, steps.frame, k)
    np.add.at(diff, steps.frame + 1, -k)
    # missing frames inside a track: the mean of the two neighbouring positions
    gap = steps.dframe > 1
    if np.any(gap):
        p = np.flatnonzero(gap)
        avg = 0.5 * (k[p] + k[p - 1])
        np.add.at(diff, steps.frame[p] - steps.dframe[p] + 1, avg)
        np.add.at(diff, steps.frame[p], -avg)
    B_obs = np.cumsum(diff)[:nf]
    lf = float(steps.label_fraction)
    B_all = B_obs / lf
    return BondLoad(dt_s=dt, n_frames=nf, label_fraction=lf, B_all=B_all,
                    A_end_s=np.cumsum(B_all) * dt)


@dataclass
class TimeBins:
    """Equal time bins over the movie; the bin of every step, landing and track end."""

    n_bins: int
    edges_s: np.ndarray
    pos_bin: np.ndarray
    start_bin: np.ndarray
    end_bin: np.ndarray

    @property
    def mid_s(self) -> np.ndarray:
        return 0.5 * (self.edges_s[1:] + self.edges_s[:-1])


def time_bins(steps: MovieSteps, n_bins: int = N_BINS) -> TimeBins:
    T = steps.n_frames * steps.dt_s
    edges = np.linspace(0.0, T, n_bins + 1)

    def which(t):
        return np.clip((np.asarray(t) / T * n_bins).astype(np.int64), 0, n_bins - 1)

    t_mid = (steps.frame - 0.5 * steps.dframe) * steps.dt_s   # first positions: their own frame
    first = steps.track_start[:-1]
    return TimeBins(n_bins=n_bins, edges_s=edges, pos_bin=which(t_mid),
                    start_bin=which((steps.frame[first] - 0.5) * steps.dt_s),
                    end_bin=which((steps.last_frame + 0.5) * steps.dt_s))


def c_of_t(kappa: float, A_bond_s: np.ndarray) -> np.ndarray:
    """c(t) = 1 − κ A(t), floored at ``C_MIN``."""
    return np.clip(1.0 - kappa * np.asarray(A_bond_s, float), C_MIN, 1.0)


def kappa_from_c_end(c_end: float, load: BondLoad) -> float:
    return (1.0 - float(c_end)) / load.A_total


# ---------------------------------------------------------------------------------------------
# Binding clock
# ---------------------------------------------------------------------------------------------

class _DepletedMovie(_Movie):
    """``fit._Movie`` with one table per distinct c of the time bins and, optionally, the
    binding multiplier u of every track integrated out (Gauss–Hermite on log u, lognormal with
    mean 1 and sd ``tau_on``; ``u_nodes`` = 1: u = 1)."""

    def __init__(self, steps: MovieSteps, n_sites: int, delta: float, sigma2: float,
                 p_gap: float, bins: TimeBins, u_nodes: int = 1, tau_on: float = 0.0,
                 v_nodes: int = 1, tau_loss: float = 0.0, drift: bool = False):
        super().__init__(steps, n_sites, delta, sigma2, p_gap)
        self.bins = bins
        self.drift = bool(drift)
        T = steps.n_frames * steps.dt_s
        self.drift_x = (bins.mid_s - 0.5 * T) / T          # −0.5 … 0.5 over the movie

        def nodes(n, tau):
            if n > 1 and tau > 0:
                vv = float(np.log1p(tau**2))
                z, w = np.polynomial.hermite_e.hermegauss(n)
                return np.exp(-0.5 * vv + np.sqrt(vv) * z), np.log(w / w.sum())
            return np.ones(1), np.zeros(1)

        u, lu = nodes(u_nodes, tau_on)
        f, lf = nodes(v_nodes, tau_loss)
        # (u, f) pairs: binding multiplier × loss multiplier, independent priors
        self.u = np.repeat(u, f.size)
        self.f_loss = np.tile(f, u.size)
        self.log_wu = np.repeat(lu, f.size) + np.tile(lf, u.size)
        self.set_c(np.ones(bins.n_bins))

    def set_c(self, c_bins: np.ndarray) -> None:
        if self.drift:   # one level per time bin: the mobility differs between bins
            uniq = np.asarray(c_bins, float)
            inv = np.arange(uniq.size)
        else:
            uniq, inv = np.unique(np.round(np.asarray(c_bins, float), 9), return_inverse=True)
        self.c_levels = uniq
        inv = inv.astype(np.int64)
        nc = uniq.size
        self.levels = [StepLevels(pos_level=inv[self.bins.pos_bin] + j * nc,
                                  start_level=inv[self.bins.start_bin] + j * nc,
                                  end_level=inv[self.bins.end_bin] + j * nc)
                       for j in range(self.u.size)]

    def tables(self, theta: np.ndarray):
        """θ = (log kon, log kloss, log D_anchor[, β]); β (only with drift) is the relative
        change of the mobility over the movie: D(t) = D·(1 + β (t − T/2)/T), all k alike."""
        kon, kloss, D = np.exp(theta[:3])
        factors = (self.u[:, None] * self.c_levels[None, :]).ravel()
        f_loss = np.repeat(self.f_loss, self.c_levels.size)
        T = build_leveled_tables(self.N, kon, kloss, ladder(D, self.N, self.delta),
                                 self.steps.dt_s, self.d_max, self.p_gap, factors, f_loss)
        if self.drift:
            beta = float(theta[3]) if len(theta) > 3 else 0.0
            g = np.tile(np.clip(1.0 + beta * self.drift_x, 0.2, None), self.u.size)
            T.Dbar *= g[:, None, None, None]
        return T

    def ll(self, theta: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Per-track log-likelihood at scales exp(x), integrated over u."""
        T = self.tables(theta)
        s = np.exp(x)
        self.n_forward += self.u.size
        lj = np.stack([self.log_wu[j] + track_loglik(self.steps, T, s, self.sigma2,
                                                     levels=self.levels[j])
                       for j in range(self.u.size)])
        return logsumexp(lj, axis=0)


def _marginal_total(m: _DepletedMovie, theta: np.ndarray, x: np.ndarray, x_sd: np.ndarray,
                    v: float, nodes: int) -> float:
    """Σ_i log ∫ L_i(θ, x) p(x) dx by adaptive Gauss–Hermite around x̂_i (fit.fit_movie)."""
    if nodes <= 1:  # plug-in x̂ (re-estimated at every grid value by profile_binding)
        return float((m.ll(theta, x) + _log_prior(x, v)).sum())
    zn, wn = np.polynomial.hermite_e.hermegauss(nodes)
    lwn = np.log(wn / wn.sum()) + 0.5 * zn**2
    vals = np.stack([lwn[j] + m.ll(theta, x + x_sd * zn[j]) + _log_prior(x + x_sd * zn[j], v)
                     for j in range(nodes)])
    return float(logsumexp(vals, axis=0).sum())


def _theta_step(m: _DepletedMovie, theta: np.ndarray, free: list, bounds: list,
                x_hat: np.ndarray, x_sd: np.ndarray, v: float, nodes: int, n_steps: int):
    """L-BFGS-B over the free entries of θ on the Gauss–Hermite marginal (central differences)."""

    def fun(th_free):
        th = theta.copy()
        th[free] = th_free
        f0 = -_marginal_total(m, th, x_hat, x_sd, v, nodes) / n_steps
        g = np.empty(len(free))
        for j, i in enumerate(free):
            e = np.zeros(theta.size)
            e[i] = FD_STEP
            g[j] = (-_marginal_total(m, th + e, x_hat, x_sd, v, nodes)
                    + _marginal_total(m, th - e, x_hat, x_sd, v, nodes)) / n_steps / (2 * FD_STEP)
        return f0, g

    return minimize(fun, theta[free], jac=True, method="L-BFGS-B",
                    bounds=[bounds[i] for i in free],
                    options={"maxiter": 40, "ftol": 1e-12, "gtol": 1e-7})


def profile_binding(steps: MovieSteps, n_sites: int, delta: float, sigma2_um2: float,
                    p_gap: float, tau_D: float, kon_per_s: float, kloss_per_s: float,
                    D_anchor_um2_s: float, x_hat: np.ndarray, x_sd: np.ndarray, load: BondLoad,
                    c_end_grid: np.ndarray, n_bins: int = N_BINS, free_D: bool = False,
                    nodes: int = 3, stop_drop: float = 30.0, u_nodes: int = 3,
                    tau_on: float = 0.18, refit_x: int = 1, v_nodes: int = 1,
                    tau_loss: float = 0.0, drift: bool = False, held_L0: float = 0.0,
                    refit_first: int = 8, refit_max: int = 6, alt_tol: float = 0.1,
                    drift0: float = 0.0, verbose: bool = False) -> pd.DataFrame:
    """Profile log-likelihood of the binding clock on a grid of c_end = c(T) (descending from 1).

    At each grid value κ = (1 − c_end)/A(T); (log kon, log kloss[, log D_anchor]) are
    re-maximised by L-BFGS-B (central differences), warm-started from the previous grid value;
    δ, σ² and p_gap stay at the κ = 0 fit; the per-track scales x = log s start there and are
    re-estimated at every grid value (``refit_x`` alternations of two Newton steps and the
    θ-step, repeated until the log-likelihood changes by less than ``alt_tol``: at most
    ``refit_first`` times at the first grid value, ``refit_max`` at the others): held fixed, they absorb the depletion signal (late landers hold fewer bonds and move
    faster, which a κ = 0 fit explains by larger scales; WP5, twin). Each track's binding
    multiplier u is integrated out (``u_nodes``, ``tau_on``): without it the clock is biased
    towards no depletion, because the particles left on the surface late in a movie are the
    sticky ones (WP5, twin). The scan stops once the profile has fallen ``stop_drop`` log units
    below its running maximum. ``held_L0`` > 0 (bonds, L0 = L_ref·rel_lps_conc) switches on the
    variant of 07 § 6.5, LPS held by bonds unavailable: c(t) = 1 − κA(t) − B_all(t)/L0 (c_end
    keeps its meaning 1 − κA(T), the cleaved part only). ``drift0`` is the starting drift β
    (the rates start at ``kon_per_s``, ``kloss_per_s``): a scan can be started from another
    scan's optimum.

    Returns one row per grid value: c_end, kappa, kon_per_s (c = 1 value), kloss_per_s,
    D_anchor_um2_s, ll_bind (natural log, marginal over the scales), seconds.
    """
    bins = time_bins(steps, n_bins)
    m = _DepletedMovie(steps, n_sites, delta, sigma2_um2, p_gap, bins, u_nodes, tau_on,
                       v_nodes, tau_loss, drift)
    v = float(np.log1p(tau_D**2))
    A_mid = load.A_at(bins.mid_s)
    held = np.zeros(bins.n_bins)
    if held_L0 > 0:   # mean bonds held per time bin / L0 (07 § 6.5 variant)
        t_f = (np.arange(load.n_frames) + 0.5) * load.dt_s
        b = np.clip(np.searchsorted(bins.edges_s, t_f, side="right") - 1, 0, bins.n_bins - 1)
        held = (np.bincount(b, load.B_all, bins.n_bins)
                / np.maximum(np.bincount(b, minlength=bins.n_bins), 1)) / held_L0
    n_steps = max(steps.n_steps, 1)
    theta = np.log([kon_per_s, kloss_per_s, D_anchor_um2_s])
    bounds = [tuple(np.log(RATE_BOUNDS_PER_S))] * 2 + [tuple(np.log(D_BOUNDS_UM2_S))]
    free = [0, 1, 2] if free_D else [0, 1]
    if drift:   # mobility drift over the movie, re-fitted with the rates (07 § 1 item 13)
        theta = np.r_[theta, drift0]
        bounds.append((-0.8, 0.8))
        free.append(3)
    rows, best = [], -np.inf
    x_hat, x_sd = np.asarray(x_hat, float).copy(), np.asarray(x_sd, float).copy()
    for c_end in np.asarray(c_end_grid, float):
        t0 = time.perf_counter()
        kappa = kappa_from_c_end(c_end, load)
        m.set_c(np.maximum(c_of_t(kappa, A_mid) - held, C_MIN))
        # iterate the x/θ alternation to convergence at every grid value (WP5): one alternation
        # left the first value (started from the κ = 0 fit without multipliers or drift) up to
        # 3.4 log units low and later, warm-started values up to 0.9 low, growing along the
        # scan: a false preference for depletion
        n_alt = max(refit_x, refit_first, 1) if not rows else max(refit_x, refit_max, 1)
        if refit_x <= 0:
            n_alt = 1
        ll_prev = -np.inf
        for i_alt in range(n_alt):
            if refit_x > 0:
                x_hat, x_sd, _ = _x_newton(m, theta, x_hat, v, n_iter=2)
            res = _theta_step(m, theta, free, bounds, x_hat, x_sd, v, nodes, n_steps)
            theta[free] = res.x
            ll_now = -float(res.fun) * n_steps
            if verbose:
                print(f"  c_end {c_end:.2f} alternation {i_alt + 1}: ll {ll_now:.3f} "
                      f"(L-BFGS-B {res.nit} it, {time.perf_counter() - t0:.0f} s)", flush=True)
            if i_alt > 0 and abs(ll_now - ll_prev) < alt_tol:
                break
            ll_prev = ll_now
        n_alt_used = i_alt + 1

        ll = -float(res.fun) * n_steps
        best = max(best, ll)
        rows.append({"c_end": float(c_end), "kappa": kappa, "kon_per_s": float(np.exp(theta[0])),
                     "kloss_per_s": float(np.exp(theta[1])),
                     "D_anchor_um2_s": float(np.exp(theta[2])), "ll_bind": ll,
                     "drift_beta": float(theta[3]) if drift else 0.0,
                     "lbfgs_iter": int(res.nit), "n_alternations": n_alt_used,
                     "n_levels": int(m.c_levels.size),
                     "seconds": time.perf_counter() - t0})
        if verbose:
            print({k: (round(val, 5) if isinstance(val, float) else val)
                   for k, val in rows[-1].items()})
        if ll < best - stop_drop:
            break
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# Landing clock
# ---------------------------------------------------------------------------------------------

def landing_times(steps: MovieSteps, end_margin: int = END_MARGIN_FRAMES
                  ) -> tuple[np.ndarray, float]:
    """Landing times (s; middle of the frame interval before the first position) of the tracks
    that landed more than ``end_margin`` frames before the end, and the end of that window."""
    first = steps.frame[steps.track_start[:-1]]
    keep = first < steps.n_frames - end_margin
    return (first[keep] - 0.5) * steps.dt_s, (steps.n_frames - end_margin) * steps.dt_s


def landing_loglik(steps: MovieSteps, load: BondLoad, c_end_grid: np.ndarray,
                   end_margin: int = END_MARGIN_FRAMES) -> np.ndarray:
    """ℓ_land at each c_end: Σ_i log c(T_i) − n log ∫₀^T_end c dt (+ constant; 0 at c_end = 1)."""
    T_i, T_end = landing_times(steps, end_margin)
    n = T_i.size
    tg = np.linspace(0.0, T_end, 2001)
    A_i, A_g = load.A_at(T_i), load.A_at(tg)
    out = []
    for c_end in np.asarray(c_end_grid, float):
        kappa = kappa_from_c_end(c_end, load)
        integral = np.trapezoid(c_of_t(kappa, A_g), tg)
        out.append(float(np.log(c_of_t(kappa, A_i)).sum() - n * np.log(integral / T_end)))
    return np.asarray(out)


# ---------------------------------------------------------------------------------------------
# One movie, end to end, and the reading of a profile
# ---------------------------------------------------------------------------------------------

C_END_GRID = np.round(np.arange(1.0, 0.0999, -0.05), 2)   # 1.00, 0.95, …, 0.10
STOP_DROP = 6.0   # stop the scan once the profile is this far below its maximum (e^-6: no mass)


def profile_movie(steps: MovieSteps, fit, x_hat: np.ndarray, x_sd: np.ndarray,
                  k_mean: np.ndarray, c_end_grid: np.ndarray = C_END_GRID,
                  steps_fit: MovieSteps | None = None, **kw) -> tuple[pd.DataFrame, BondLoad]:
    """Binding and landing profiles of one movie from its κ = 0 fit (any object with the
    attributes of ``fit.MovieFit``: n_sites, delta, sigma2_um2, p_gap, tau_D, kon_per_s,
    kloss_per_s, D_anchor_um2_s) and the posterior mean k at every position of ``steps``.
    ``steps_fit`` (same tracks, e.g. ``prep.thin_steps``) is used for the binding clock if
    given; the bond load and the landings always come from ``steps``."""
    load = bond_load(steps, k_mean)
    pr = profile_binding(steps if steps_fit is None else steps_fit, fit.n_sites, fit.delta, fit.sigma2_um2, fit.p_gap, fit.tau_D,
                         fit.kon_per_s, fit.kloss_per_s, fit.D_anchor_um2_s, x_hat, x_sd, load,
                         c_end_grid, **kw)
    pr["ll_land"] = landing_loglik(steps, load, pr.c_end.to_numpy())
    pr["A_total_bond_s"] = load.A_total
    return pr, load


def read_profile(c_end: np.ndarray, ll: np.ndarray, level: float = 1.92) -> dict:
    """Maximum (parabola through the best grid point and its neighbours), the drop at c_end = 1
    (evidence against depletion, ≥ 0) and the interval where ll ≥ max − level (95 %: 1.92),
    by linear interpolation; an interval end at the edge of the scan is reported as that edge."""
    c = np.asarray(c_end, float)
    y = np.asarray(ll, float)
    o = np.argsort(c)
    c, y = c[o], y[o]
    j = int(np.argmax(y))
    c_hat, y_hat = c[j], y[j]
    if 0 < j < c.size - 1:
        A = np.vstack([c[j - 1:j + 2] ** 2, c[j - 1:j + 2], np.ones(3)]).T
        a, b, cc = np.linalg.solve(A, y[j - 1:j + 2])
        if a < 0:
            c_hat = float(np.clip(-b / (2 * a), c[j - 1], c[j + 1]))
            y_hat = float(a * c_hat**2 + b * c_hat + cc)
    thr = y_hat - level

    def cross(idx):
        for i0, i1 in zip(idx[:-1], idx[1:]):
            if y[i1] < thr <= y[i0]:
                return float(c[i0] + (thr - y[i0]) * (c[i1] - c[i0]) / (y[i1] - y[i0]))
        return float(c[idx[-1]])

    lo = cross(list(range(j, -1, -1)))
    hi = cross(list(range(j, c.size)))
    at_one = y[c == 1.0]
    return {"c_hat": float(c_hat), "ll_max": float(y_hat), "c_lo": lo, "c_hi": hi,
            "drop_at_1": float(y_hat - at_one[0]) if at_one.size else float("nan")}
