"""Identified (reduced) digital twin of thermal drift.

    d_k(t) = sum_m A_km * x_m(t) + v_k * t + c_k ,     x_m = LowPass_{tau_m}[u](t)

u(t) is one observed temperature signal (a holder sensor, or the programmed setpoint for
pure forecasting). Each x_m is the state of a first-order thermal mode with time constant
tau_m (shared by the three axes: thermal modes are properties of the instrument, the
amplitudes A_km in nm/K are how each mode projects on each axis). v_k is a linear
(creep / room) drift and c_k an offset.

Fitting
-------
* Least squares: variable projection -- for given taus the model is linear in (A, v, c);
  taus are optimised by Nelder-Mead on log scale from several starts.
* Bayesian: emcee over (log tau_1..M, log sigma_x,y,z) with the linear coefficients
  integrated out analytically under a broad Gaussian prior; posterior draws of the linear
  coefficients are then sampled exactly from their conditional Gaussian.

Observations are frame-averaged drifts (what image registration provides), so the model is
averaged over each observation window before comparison.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.signal import lfilter

TAU_MIN, TAU_MAX = 3.0, 3.0e4
SIG_MIN, SIG_MAX = 1e-2, 1e3
PRIOR_SD = 1e3  # prior s.d. of (column-normalised) linear coefficients


def modes(u, dt, taus):
    """First-order low-pass states of input u (starting at steady state u[0])."""
    u0 = u[0]
    X = []
    for tau in taus:
        a = np.exp(-dt / tau)
        y, _ = lfilter([1 - a], [1, -a], u - u0, zi=[0.0])
        X.append(y)
    return np.stack(X, -1)


def design(t, u, taus, windows=None):
    """Design matrix [modes..., t, 1] evaluated on grid t or averaged over windows
    [(i0, i1)] of grid indices."""
    dt = t[1] - t[0]
    F = np.column_stack([modes(u, dt, taus), t, np.ones_like(t)])
    if windows is None:
        return F
    cs = np.vstack([np.zeros(F.shape[1]), np.cumsum(F, 0)])
    i0, i1 = windows[:, 0], windows[:, 1]
    return (cs[i1] - cs[i0]) / (i1 - i0)[:, None]


def windows_from_times(t, t_start, duration):
    i0 = np.searchsorted(t, t_start)
    i1 = np.searchsorted(t, np.asarray(t_start) + duration)
    return np.column_stack([i0, np.maximum(i1, i0 + 1)])


@dataclass
class Fit:
    M: int
    taus: np.ndarray         # (M,)
    beta: np.ndarray         # (3, M+2) linear coefficients per axis [A..., v, c]
    sigma: np.ndarray        # (3,) residual s.d. of observations
    input_name: str
    rss: float = np.nan
    n_obs: int = 0
    samples: dict | None = None   # posterior draws: taus (S,M), beta (S,3,M+2), sigma (S,3)

    @property
    def n_params(self):
        return self.M + 3 * (self.M + 2) + 3

    def bic(self):
        """BIC with per-axis Gaussian noise (sigma_k at its ML value)."""
        n = [len(y) for _, y in self.clean_obs]
        ll = sum(-0.5 * nk * (np.log(2 * np.pi * sk**2) + 1) for nk, sk in zip(n, self.sigma))
        return -2 * ll + self.n_params * np.log(sum(n))

    def predict(self, t, u, windows=None):
        F = design(t, u, self.taus, windows)
        return F @ self.beta.T

    def predict_samples(self, t, u, n=200, windows=None, rng=None, include_noise=False):
        """Posterior predictive draws (n, len, 3)."""
        rng = rng or np.random.default_rng(0)
        S = self.samples
        idx = rng.choice(len(S["taus"]), size=min(n, len(S["taus"])), replace=False)
        out = []
        for i in idx:
            F = design(t, u, S["taus"][i], windows)
            y = F @ S["beta"][i].T
            if include_noise:
                y = y + rng.normal(0, 1, y.shape) * S["sigma"][i]
            out.append(y)
        return np.array(out)

    def summary(self):
        rows = {f"tau_{m+1}_s": self.taus[m] for m in range(self.M)}
        for k, ax in enumerate("xyz"):
            for m in range(self.M):
                rows[f"A_{ax}{m+1}_nm_per_K"] = self.beta[k, m]
            rows[f"v_{ax}_nm_per_min"] = self.beta[k, self.M] * 60
            rows[f"sigma_{ax}_nm"] = self.sigma[k]
        if self.samples is not None:
            S = self.samples
            for m in range(self.M):
                lo, hi = np.percentile(S["taus"][:, m], [5, 95])
                rows[f"tau_{m+1}_s_90CI"] = (lo, hi)
            for k, ax in enumerate("xyz"):
                for m in range(self.M):
                    lo, hi = np.percentile(S["beta"][:, k, m], [5, 95])
                    rows[f"A_{ax}{m+1}_nm_per_K_90CI"] = (lo, hi)
        return rows


def _obs_design(t, u, taus, obs):
    """Per-axis observed design matrices: obs = [(Op_k sparse n_k x n_t, y_k)] * 3."""
    F = design(t, u, taus)
    return [op @ F for op, _ in obs]


def fit_lsq(t, u, obs, M=3, input_name="u", n_starts=12, seed=0, reject=5.0, init_taus=None):
    """Variable-projection least squares with per-axis observation operators.
    One pass of outlier rejection (|r| > reject * 1.4826 MAD) is applied."""
    rng = np.random.default_rng(seed)
    obs = [(op, np.asarray(y, float)) for op, y in obs]

    def solve(taus, obs_):
        Fs = _obs_design(t, u, taus, obs_)
        B, R = [], []
        for F, (_, y) in zip(Fs, obs_):
            b, *_ = np.linalg.lstsq(F, y, rcond=None)
            B.append(b); R.append(y - F @ b)
        return np.array(B), R

    def run(obs_):
        scale = [np.std(y) + 1e-9 for _, y in obs_]
        nrm = [len(y) for _, y in obs_]

        def cost(lt):
            if np.any(lt < np.log(TAU_MIN)) or np.any(lt > np.log(TAU_MAX)):
                return 1e30
            _, R = solve(np.exp(np.sort(lt)), obs_)
            return float(sum(((r / sc) ** 2).sum() / n for r, sc, n in zip(R, scale, nrm)))

        best = None
        starts = [np.log(np.sort(init_taus))] if init_taus is not None else []
        starts += [np.sort(rng.uniform(np.log(10), np.log(1e4), M)) for _ in range(n_starts)]
        for lt0 in starts:
            r = minimize(cost, lt0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-10, maxiter=4000))
            if best is None or r.fun < best.fun:
                best = r
        return np.exp(np.sort(best.x))

    taus = run(obs)
    if reject:
        _, R = solve(taus, obs)
        new = []
        for (op, y), r in zip(obs, R):
            mad = 1.4826 * np.median(np.abs(r - np.median(r))) + 1e-9
            keep = np.abs(r) < reject * mad
            new.append((op[keep], y[keep]))
        obs = new
        taus = run(obs)
    B, R = solve(taus, obs)
    sigma = np.array([r.std() for r in R]) + 1e-6
    rss = float(sum(((r / sg) ** 2).sum() for r, sg in zip(R, sigma)))
    f = Fit(M, taus, B, sigma, input_name, rss=float(sum((r**2).sum() for r in R)), n_obs=int(sum(len(r) for r in R)))
    f.clean_obs = obs
    f.chi2_norm = rss
    return f


def _log_marginal(F, y, sigma):
    """log p(y | F, sigma) with beta ~ N(0, PRIOR_SD^2 diag(1/colnorm^2)) integrated out."""
    n, p = F.shape
    cn = np.sqrt((F**2).mean(0))
    cn = np.where(cn > 1e-12, cn, 1.0)
    Fs = F / cn
    Lam = Fs.T @ Fs / sigma**2 + np.eye(p) / PRIOR_SD**2
    b = Fs.T @ y / sigma**2
    try:
        Lc = np.linalg.cholesky(Lam)
    except np.linalg.LinAlgError:
        return -np.inf, None
    z = np.linalg.solve(Lc, b)
    logdet = 2 * np.log(np.diag(Lc)).sum()
    ll = -0.5 * (y @ y / sigma**2 - z @ z) - 0.5 * logdet - n * np.log(sigma) - p * np.log(PRIOR_SD) - 0.5 * n * np.log(2 * np.pi)
    return ll, (Lc, b, cn)


def fit_mcmc(t, u, lsq: Fit, n_walkers=24, n_steps=1500, burn=500, thin=5, seed=0, progress=False):
    """Posterior over (log taus, log sigmas); linear coefficients marginalised and then
    drawn exactly from their Gaussian conditional. Uses the outlier-cleaned obs of `lsq`."""
    import emcee

    obs = lsq.clean_obs
    M = lsq.M
    ndim = M + 3
    lo_t, hi_t = np.log(TAU_MIN), np.log(TAU_MAX)

    def logp(th):
        lt, ls = th[:M], th[M:]
        if np.any(lt < lo_t) or np.any(lt > hi_t) or np.any(np.diff(lt) <= 0):
            return -np.inf
        if np.any(ls < np.log(SIG_MIN)) or np.any(ls > np.log(SIG_MAX)):
            return -np.inf
        Fs = _obs_design(t, u, np.exp(lt), obs)
        tot = 0.0
        for k, (F, (_, y)) in enumerate(zip(Fs, obs)):
            ll, _ = _log_marginal(F, y, np.exp(ls[k]))
            tot += ll
        return tot

    rng = np.random.default_rng(seed)
    th0 = np.concatenate([np.log(lsq.taus), np.log(lsq.sigma)])
    p0 = th0 + 1e-3 * rng.standard_normal((n_walkers, ndim))
    p0[:, :M] = np.sort(p0[:, :M], axis=1)
    sampler = emcee.EnsembleSampler(n_walkers, ndim, logp)
    sampler.random_state = np.random.RandomState(seed).get_state()   # emcee copies the global state otherwise
    sampler.run_mcmc(p0, n_steps, progress=progress)
    chain = sampler.get_chain(discard=burn, thin=thin, flat=True)
    lp = sampler.get_log_prob(discard=burn, thin=thin, flat=True)

    taus_s, beta_s, sig_s = [], [], []
    for th in chain:
        taus = np.exp(th[:M]); sig = np.exp(th[M:])
        Fs = _obs_design(t, u, taus, obs)
        B = []
        for k, (F, (_, y)) in enumerate(zip(Fs, obs)):
            _, (Lc, b, cn) = _log_marginal(F, y, sig[k])
            mu = np.linalg.solve(Lc.T, np.linalg.solve(Lc, b))
            draw = mu + np.linalg.solve(Lc.T, rng.standard_normal(len(mu)))
            B.append(draw / cn)
        taus_s.append(taus); beta_s.append(B); sig_s.append(sig)
    S = dict(taus=np.array(taus_s), beta=np.array(beta_s), sigma=np.array(sig_s), logp=lp,
             acceptance=float(np.mean(sampler.acceptance_fraction)))
    try:
        S["autocorr"] = sampler.get_autocorr_time(discard=burn, quiet=True)
    except Exception:  # noqa: BLE001
        S["autocorr"] = np.full(ndim, np.nan)
    fit = Fit(M, np.median(S["taus"], 0), np.median(S["beta"], 0), np.median(S["sigma"], 0),
              lsq.input_name, rss=lsq.rss, n_obs=lsq.n_obs, samples=S)
    fit.clean_obs = obs
    return fit


def obs_groups(op, t, t0, frame_time):
    """Frame index of each observation row (latest time it depends on)."""
    op = op.tocsr()
    last = np.array([op.indices[op.indptr[i]:op.indptr[i + 1]].max() if op.indptr[i + 1] > op.indptr[i] else 0
                     for i in range(op.shape[0])])
    return ((t[last] - t0) // frame_time).astype(int)


def block_bootstrap(t, u, fit: Fit, t0, frame_time, block=5, n_boot=40, seed=0):
    """Moving-block bootstrap over frames (keeps within-frame and short-range temporal
    correlation of the residuals). Returns list of (taus, beta)."""
    rng = np.random.default_rng(seed)
    obs = fit.clean_obs
    groups = [obs_groups(op, t, t0, frame_time) for op, _ in obs]
    n_frames = int(max(g.max() for g in groups)) + 1
    out = []
    for b in range(n_boot):
        starts = rng.integers(0, max(1, n_frames - block + 1), size=int(np.ceil(n_frames / block)))
        frames = np.concatenate([np.arange(s0, s0 + block) for s0 in starts])[:n_frames]
        new = []
        for (op, y), g in zip(obs, groups):
            idx = np.concatenate([np.where(g == f)[0] for f in frames])
            new.append((op[idx], y[idx]))
        f = fit_lsq(t, u, new, M=fit.M, input_name=fit.input_name, n_starts=2, seed=b, reject=0,
                    init_taus=fit.taus)
        out.append((f.taus, f.beta))
    return out


class BiasKalman:
    """Online assimilation: per-axis random-walk bias b on top of the twin prediction,
    updated with each registered frame offset. q in nm^2/s, r in nm^2."""

    def __init__(self, q=0.5, r=4.0, p0=100.0):
        self.b = np.zeros(3); self.P = np.full(3, p0); self.q = q; self.r = r; self.t = None

    def predict(self, t):
        if self.t is not None:
            self.P = self.P + self.q * (t - self.t)
        self.t = t
        return self.b.copy(), self.P.copy()

    def update(self, t, residual):
        self.predict(t)
        K = self.P / (self.P + self.r)
        self.b = self.b + K * (residual - self.b)
        self.P = (1 - K) * self.P


def _input_sim(setpoint, g, tau, tau_cool, y0=0.0, dt=1.0):
    """Sensor forecast from the programme: first-order lag towards g*setpoint, but the
    signal cannot fall faster than passive (natural) cooling with time constant tau_cool."""
    a = np.exp(-dt / tau)
    b = np.exp(-dt / tau_cool) if np.isfinite(tau_cool) else 0.0
    sp = np.asarray(setpoint, float)
    y = np.empty_like(sp)
    yi = y0
    for i, s_ in enumerate(sp):
        lin = a * yi + (1 - a) * g * s_
        yi = max(lin, b * yi) if b > 0 else lin
        y[i] = yi
    return y


def fit_input_model(u_meas, setpoint, dt=1.0):
    """Identify (g, tau, tau_cool) of the programme -> sensor model on calibration data.
    Linear part by grid + closed-form gain; passive-cooling limit by grid search."""
    best = None
    for tau in np.geomspace(2, 600, 60):
        a = np.exp(-dt / tau)
        base, _ = lfilter([1 - a], [1, -a], setpoint, zi=[0.0])
        g = float(base @ u_meas / (base @ base))
        err = float(np.mean((g * base - u_meas) ** 2))
        if best is None or err < best[0]:
            best = (err, g, tau)
    _, g, tau = best
    best_c = (best[0], np.inf)
    for tc in np.geomspace(60, 20000, 50):
        err = float(np.mean((_input_sim(setpoint, g, tau, tc) - u_meas) ** 2))
        if err < best_c[0]:
            best_c = (err, tc)
    return g, tau, best_c[1]


def programme_to_input(setpoint, g, tau, tau_cool=np.inf, y0=0.0, dt=1.0):
    return _input_sim(setpoint, g, tau, tau_cool, y0, dt)


def hybrid_input(u_meas, setpoint, i0, g, tau, tau_cool=np.inf, mode="offset", avg=60):
    """Causal forecast of the twin's input sensor: measured history up to sample i0, then the
    programme-driven input model.

    mode="relax":  the model is restarted from the last reading and relaxes to its own steady
                   state g*setpoint. Any per-run sensor bias then shows up as a spurious transient
                   right after i0 (this was our first implementation; see docs/model.md).
    mode="offset": the model is simulated over the whole programme and the current offset
                   (mean of measured - model over the last `avg` samples) is carried forward. This
                   keeps the forecast continuous and stationary when the instrument is settled.
    """
    u_hat = np.array(u_meas, float).copy()
    if mode == "relax":
        u_hat[i0 + 1:] = programme_to_input(setpoint[i0 + 1:], g, tau, tau_cool, y0=u_meas[i0])
        return u_hat
    y = programme_to_input(setpoint, g, tau, tau_cool, y0=0.0)
    lo = max(0, i0 - avg + 1)
    e = float(np.mean(u_meas[lo:i0 + 1] - y[lo:i0 + 1]))
    u_hat[i0 + 1:] = y[i0 + 1:] + e
    return u_hat
