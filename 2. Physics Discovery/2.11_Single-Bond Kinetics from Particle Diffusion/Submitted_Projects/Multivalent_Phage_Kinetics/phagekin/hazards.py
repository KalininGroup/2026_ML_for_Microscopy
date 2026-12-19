"""State-conditioned bond-gain / bond-loss hazards and their scaling laws (Stage 5).

Counting convention (model-free, from frame-sampled states): an interval [t-1, t] that starts in
state k contributes its duration to the exposure T_k. A jump k -> k' > k is decomposed into unit
gains from k, k+1, ..., k'-1 (and analogously for losses), each attributed to the state it leaves.
With posterior (soft) states the same quantities use the pair posteriors xi_t(i, j).

Scaling laws, fitted by Poisson maximum likelihood with log-exposure offsets:
    gains_k ~ Poisson(T_k * kon * (N - k)^beta)      (early movie, c ~ 1)
    losses_k ~ Poisson(T_k * kloss * k^gamma)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize


def pair_counts(k_prev, k_next, dt, N, w=None):
    """Exposure T[k], unit gains G[k], unit losses L[k] (index k-1) from hard state pairs."""
    w = np.ones(len(k_prev)) if w is None else w
    T = np.bincount(k_prev - 1, w * dt, N)
    G = np.zeros(N); L = np.zeros(N)
    d = k_next - k_prev
    for m in range(1, N):          # unit steps; jumps of size m distribute over m leaving states
        up = d >= m
        if up.any():
            G += np.bincount(k_prev[up] + m - 2, w[up], N)
        dn = d <= -m
        if dn.any():
            L += np.bincount(k_prev[dn] - m, w[dn], N)
    return T, G, L


def soft_pair_counts(xi_sum, dt_sum_by_state, N):
    """Same from summed pair posteriors xi_sum[i, j] (counts) and posterior exposure per state."""
    G = np.zeros(N); L = np.zeros(N)
    for i in range(N):
        for j in range(N):
            if j > i:
                G[i:j] += xi_sum[i, j]
            elif j < i:
                L[j + 1:i + 1] += xi_sum[i, j]
    return dt_sum_by_state, G, L


def poisson_fit(counts, exposure, x, free_exponent=True):
    """Fit counts_k ~ Poisson(exposure_k * a * x_k^b). Returns (a, b, nll). b fixed to 1 if not free."""
    ok = (exposure > 0) & (x > 0)
    c, E, lx = counts[ok], exposure[ok], np.log(x[ok])

    def nll(th):
        la = th[0]; b = th[1] if free_exponent else 1.0
        mu = E * np.exp(la + b * lx)
        return float(np.sum(mu - c * np.log(np.maximum(mu, 1e-300))))

    th0 = [np.log(max(c.sum(), 1) / np.sum(E * x[ok])), 1.0] if free_exponent else [np.log(max(c.sum(), 1) / np.sum(E * x[ok]))]
    r = minimize(nll, th0, method="Nelder-Mead", options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
    return float(np.exp(r.x[0])), (float(r.x[1]) if free_exponent else 1.0), float(r.fun)


def fit_laws(T, G, L, N, T_early=None, G_early=None):
    """Gain law on early data (if given) and loss law on all data, plus LRTs for exponent = 1."""
    k = np.arange(1, N + 1)
    Tg = T if T_early is None else T_early
    Gg = G if G_early is None else G_early
    sel = k < N
    kon, beta, nll_b = poisson_fit(Gg[sel], Tg[sel], (N - k)[sel])
    kon1, _, nll_b1 = poisson_fit(Gg[sel], Tg[sel], (N - k)[sel], free_exponent=False)
    sel = k > 0
    kloss, gamma, nll_g = poisson_fit(L, T, k.astype(float))
    kloss1, _, nll_g1 = poisson_fit(L, T, k.astype(float), free_exponent=False)
    return dict(kon=kon, beta=beta, kon_beta1=kon1, lrt_beta=2 * (nll_b1 - nll_b),
                kloss=kloss, gamma=gamma, kloss_gamma1=kloss1, lrt_gamma=2 * (nll_g1 - nll_g))


def _prof_gain(beta, U, T, x):
    """Profile Poisson NLL of U[b,k] ~ Pois(T[b,k] a_b x_k^beta) over the per-bin a_b."""
    w = T * x[None, :] ** beta
    a = U.sum(1) / np.maximum(w.sum(1), 1e-300)
    mu = a[:, None] * w
    return float(np.sum(mu - U * np.log(np.maximum(mu, 1e-300)))), a


def _prof_loss(gamma, L, T, k):
    w = T * k ** gamma
    a = L.sum() / max(w.sum(), 1e-300)
    mu = a * w
    return float(np.sum(mu - L * np.log(np.maximum(mu, 1e-300)))), a


def fit_laws_expected(up_b, T_b, dn, T, n_detach, N):
    """Gain/loss exponents from CT-HMM expected counts (one EM step from the beta = gamma = 1 fit).

    up_b[b, k-1], T_b[b, k-1]: expected unit gains / exposure per time bin and state; dn[k-1], T[k-1] the
    same for losses (dn[0] is replaced by n_detach, the expected number of 1 -> 0 transitions). The gain law
    keeps a free rate a_b = kon c(t_b) per bin, so depletion cannot masquerade as beta != 1.
    Because the counts are expectations under the null model, the estimates are shrunk toward 1 and
    dQ = 2 (Q(free) - Q(1)) is a lower bound on the likelihood-ratio statistic (EM ascent property).
    """
    from scipy.optimize import minimize_scalar
    k = np.arange(1, N + 1).astype(float)
    U, Tg, x = up_b[:, :N - 1], T_b[:, :N - 1], (N - k[:N - 1])
    rb = minimize_scalar(lambda b: _prof_gain(b, U, Tg, x)[0], bounds=(-1, 3), method="bounded")
    nb1, a1 = _prof_gain(1.0, U, Tg, x)
    L = np.asarray(dn, float).copy(); L[0] = n_detach
    rg = minimize_scalar(lambda g: _prof_loss(g, L, T, k)[0], bounds=(-1, 3), method="bounded")
    ng1, kl1 = _prof_loss(1.0, L, T, k)
    # curvature-based SE (treats expected counts as observed -> lower bound on the true SE)
    def se(f, th, h=1e-3):
        c = (f(th + h) - 2 * f(th) + f(th - h)) / h ** 2
        return float(1 / np.sqrt(c)) if c > 0 else np.nan
    return dict(beta=float(rb.x), dQ_beta=2 * (nb1 - rb.fun), se_beta=se(lambda b: _prof_gain(b, U, Tg, x)[0], rb.x),
                gamma=float(rg.x), dQ_gamma=2 * (ng1 - rg.fun), se_gamma=se(lambda g: _prof_loss(g, L, T, k)[0], rg.x),
                kon0=float(a1[0]), kloss=float(kl1), n_gain=float(U.sum()), n_loss=float(L.sum()))
