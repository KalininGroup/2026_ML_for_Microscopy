"""LPS depletion c(t): two independent reconstructions and the mass-balance fit (Stages 6-7).

Observables per movie, on a common grid of time bins b (width Delta_b):
  arrivals   a_b  = number of new tracks first seen in bin b (tracks present at frame 0 excluded)
             E[a_b] = lambda0 * c(t_b) * Delta_b            (lambda0 absorbs label fraction, particle conc.)
  rebinding  U_b  = expected number of upward transitions (CT-HMM, end-point conditioned)
             F_b  = expected free-site exposure  sum_k (N-k) T_k,b
             E[U_b] = kon * c(t_b) * F_b
Mass balance (every digestion removes one LPS; B_total = all bonds incl. unlabelled particles):
  -dc/dt = (kdig / LPS0) B_total(t)   =>   c(t) = 1 - kappa * I(t),  I(t) = int_0^t B_total,  kappa = kdig/LPS0.
The joint Poisson model shares c(t) between the two observables; kappa = 0 is the no-digestion model.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar


def isotonic_decreasing(y, w):
    """Weighted PAVA for a non-increasing fit."""
    y = list(-np.asarray(y, float)); w = list(np.asarray(w, float))
    vals, wts, cnt = [], [], []
    for yi, wi in zip(y, w):
        vals.append(yi); wts.append(wi); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            ww = wts[-2] + wts[-1]; cc = cnt[-2] + cnt[-1]
            vals[-2:] = [v]; wts[-2:] = [ww]; cnt[-2:] = [cc]
    out = np.concatenate([[v] * c for v, c in zip(vals, cnt)])
    return -out


def rate_curve(counts, exposure):
    """Raw and monotone (non-increasing, Poisson-PAVA) rate per bin, normalised to the first bin."""
    raw = counts / np.maximum(exposure, 1e-12)
    iso = isotonic_decreasing(raw, exposure)
    r0 = iso[0] if iso[0] > 0 else raw[raw > 0][0]
    return raw / r0, iso / r0, r0


def c_model(kappa, I):
    return np.clip(1.0 - kappa * I, 1e-6, None)


def joint_fit(a, Delta, U, F, I):
    """Poisson MLE of (lambda0, kon, kappa >= 0) for the shared-c(t) mass-balance model.

    Returns dict with estimates, log-likelihoods for kappa free / kappa = 0 and the LRT statistic
    (boundary-corrected p-value: 0.5 * chi2_1 survival).
    """
    from scipy.stats import chi2

    def nll_given_kappa(kappa):
        c = c_model(kappa, I)
        lam0 = a.sum() / np.sum(c * Delta)        # closed-form profile MLEs
        kon = U.sum() / np.sum(c * F)
        mu_a, mu_u = lam0 * c * Delta, kon * c * F
        nll = np.sum(mu_a - a * np.log(np.maximum(mu_a, 1e-300))) + np.sum(mu_u - U * np.log(np.maximum(mu_u, 1e-300)))
        return nll, lam0, kon

    kmax = 0.999 / max(I.max(), 1e-12)
    r = minimize_scalar(lambda k: nll_given_kappa(k)[0], bounds=(0.0, kmax), method="bounded",
                        options=dict(xatol=1e-12 * kmax + 1e-15))
    nll1, lam0, kon = nll_given_kappa(r.x)
    nll0, lam00, kon0 = nll_given_kappa(0.0)
    if nll0 < nll1:
        nll1, lam0, kon, kap = nll0, lam00, kon0, 0.0
    else:
        kap = float(r.x)
    lrt = max(2 * (nll0 - nll1), 0.0)
    return dict(kappa=kap, lambda0=lam0, kon=kon, kon_nodig=kon0, nll=nll1, nll0=nll0, lrt=lrt,
                p_value=0.5 * chi2.sf(lrt, 1) if lrt > 0 else 1.0)


def single_fit(y, E, I):
    """kappa from one observable only (Poisson y ~ r0 * c(t) * E)."""
    def nll(k):
        c = c_model(k, I)
        r0 = y.sum() / np.sum(c * E)
        mu = r0 * c * E
        return np.sum(mu - y * np.log(np.maximum(mu, 1e-300)))
    kmax = 0.999 / max(I.max(), 1e-12)
    r = minimize_scalar(nll, bounds=(0.0, kmax), method="bounded")
    return float(r.x) if nll(r.x) < nll(0.0) else 0.0


def _nll_movie(kappa, a, Delta, U, F, I):
    c = c_model(kappa, I)
    lam0 = a.sum() / np.sum(c * Delta)
    kon = U.sum() / np.sum(c * F)
    mu_a, mu_u = lam0 * c * Delta, kon * c * F
    nll = np.sum(mu_a - a * np.log(np.maximum(mu_a, 1e-300))) + np.sum(mu_u - U * np.log(np.maximum(mu_u, 1e-300)))
    return nll, lam0, kon


def pooled_fit(movies):
    """Shared kappa across several movies of one condition (per-movie lambda0, kon profiled out).

    movies: list of dicts with a, Delta, U, F, I. Returns kappa, LRT vs kappa = 0, per-movie kon at the
    pooled kappa, and a profile-likelihood 95% interval for kappa.
    """
    from scipy.stats import chi2
    kmax = 0.999 / max(max(m["I"].max() for m in movies), 1e-12)
    f = lambda k: sum(_nll_movie(k, m["a"], m["Delta"], m["U"], m["F"], m["I"])[0] for m in movies)
    r = minimize_scalar(f, bounds=(0.0, kmax), method="bounded", options=dict(xatol=1e-12 * kmax + 1e-15))
    n0 = f(0.0)
    kap, n1 = (float(r.x), float(r.fun)) if r.fun < n0 else (0.0, n0)
    lrt = max(2 * (n0 - n1), 0.0)
    grid = np.linspace(0, kmax, 400)
    prof = np.array([f(k) for k in grid])
    inside = grid[prof - n1 <= 1.92]
    kons = [_nll_movie(kap, m["a"], m["Delta"], m["U"], m["F"], m["I"])[2] for m in movies]
    # quasi-Poisson over-dispersion: Pearson X^2 / dof at the fitted model (expected counts and particle-level
    # rate heterogeneity make the counts noisier than Poisson; the plain LRT is anti-conservative)
    X2, nobs = 0.0, 0
    for m in movies:
        _, lam0, kon = _nll_movie(kap, m["a"], m["Delta"], m["U"], m["F"], m["I"])
        c = c_model(kap, m["I"])
        for y, mu in ((m["a"], lam0 * c * m["Delta"]), (m["U"], kon * c * m["F"])):
            ok = mu > 0
            X2 += float(np.sum((y[ok] - mu[ok]) ** 2 / mu[ok])); nobs += int(ok.sum())
    dof = max(nobs - (2 * len(movies) + 1), 1)
    phi = max(X2 / dof, 1.0)
    lrt_q = lrt / phi
    inside_q = grid[(prof - n1) / phi <= 1.92]
    return dict(kappa=kap, lrt=lrt, p_value=0.5 * chi2.sf(lrt, 1) if lrt > 0 else 1.0, phi=phi, lrt_q=lrt_q,
                p_value_q=0.5 * chi2.sf(lrt_q, 1) if lrt_q > 0 else 1.0,
                kappa_lo_q=float(inside_q.min()) if len(inside_q) else 0.0,
                kappa_hi_q=float(inside_q.max()) if len(inside_q) else kmax,
                kappa_lo=float(inside.min()) if len(inside) else 0.0, kappa_hi=float(inside.max()) if len(inside) else kmax,
                kon=kons)
