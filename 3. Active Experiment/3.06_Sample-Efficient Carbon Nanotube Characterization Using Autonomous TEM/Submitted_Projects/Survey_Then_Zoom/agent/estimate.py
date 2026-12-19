"""Diameter-distribution estimator: measured outer diameters (+ weights) -> a smooth list of quantiles for score.py.

Model (matches the structure seen in train): a mixture of log-normal kinds that share one sigma. Fitted by EM in
log-diameter with
  - kinds initialised from the prior mixture (reactor log), medians shrunk toward the prior with pseudo-counts,
  - Dirichlet pseudo-counts on the weights, an inverse-gamma-like pseudo-count on sigma,
  - known measurement noise (relative, in log units) subtracted from the fitted width,
  - an optional extra 'free' kind seeded at the largest outlier cluster, kept only if it improves BIC.
With no measurements it returns the prior. Image-free; no truth.
"""
import numpy as np

Q_DEFAULT = 2000


def _lognorm_mix_quantiles(w, med, sig, n=Q_DEFAULT, floor=0.4, iters=60):
    """Exact quantiles of sum_k w_k LogNormal(med_k, sig_k) by bisection on the CDF (deterministic, fast)."""
    from scipy.special import ndtr
    w = np.asarray(w, float); w = w / w.sum(); lm = np.log(np.asarray(med, float)); sig = np.asarray(sig, float)
    q = (np.arange(n) + 0.5) / n
    lo = np.full(n, np.log(0.05)); hi = np.full(n, float(np.max(lm + 9 * sig)))
    for _ in range(iters):
        x = (lo + hi) / 2
        c = (w[:, None] * ndtr((x[None] - lm[:, None]) / sig[:, None])).sum(0)
        m = c < q; lo[m] = x[m]; hi[~m] = x[~m]
    return np.maximum(np.exp((lo + hi) / 2), floor)


def mixture_quantiles(kinds, n=Q_DEFAULT, floor=0.4, **_):
    """Quantiles (nm) of a log-normal mixture [{weight, median_nm, sigma}], floored at 0.4 nm like score.py."""
    return _lognorm_mix_quantiles([k["weight"] for k in kinds], [k["median_nm"] for k in kinds],
                                  [k["sigma"] for k in kinds], n, floor)


def _em(y, wt, mu, pi, s, mu0, n_mu, a_pi, s0, n_s, meas, iters=200):
    """EM on log-diameters y with sample weights wt. Shared sigma s (true, i.e. excluding measurement noise)."""
    K = len(mu)
    for _ in range(iters):
        tot = np.sqrt(s ** 2 + meas ** 2)
        ll = -0.5 * ((y[:, None] - mu[None]) / tot) ** 2 + np.log(pi[None] + 1e-300)
        r = np.exp(ll - ll.max(1, keepdims=True)); r /= r.sum(1, keepdims=True); r *= wt[:, None]
        nk = r.sum(0)
        mu_new = (r * y[:, None]).sum(0) + n_mu * mu0
        mu_new = mu_new / (nk + n_mu)
        pi_new = (nk + a_pi) / (nk.sum() + a_pi.sum())
        ss = (r * (y[:, None] - mu_new[None]) ** 2).sum() + n_s * (s0 ** 2 + meas ** 2)
        tot2 = ss / (nk.sum() + n_s)
        s_new = np.sqrt(max(tot2 - meas ** 2, 0.03 ** 2))
        done = np.abs(mu_new - mu).max() < 1e-6 and abs(s_new - s) < 1e-6
        mu, pi, s = mu_new, pi_new, s_new
        if done:
            break
    tot = np.sqrt(s ** 2 + meas ** 2)
    comp = pi[None] * np.exp(-0.5 * ((y[:, None] - mu[None]) / tot) ** 2) / tot
    loglik = (wt * np.log(comp.sum(1) + 1e-300)).sum()
    return mu, pi, s, loglik


def fit(diams_nm, prior_kinds, weights=None, meas_rel=0.06, n_mu=8.0, n_pi=8.0, n_s=8.0, allow_extra=True):
    """Posterior mixture [{weight, median_nm, sigma}] from measured outer diameters and the prior mixture."""
    d = np.asarray(diams_nm, float)
    if d.size == 0:
        return [dict(k) for k in prior_kinds]
    wt = np.ones_like(d) if weights is None else np.asarray(weights, float)
    y = np.log(np.maximum(d, 0.3))
    mu0 = np.log([k["median_nm"] for k in prior_kinds]); pi0 = np.array([k["weight"] for k in prior_kinds], float)
    pi0 /= pi0.sum(); s0 = float(np.median([k["sigma"] for k in prior_kinds]))
    meas = np.log1p(meas_rel)
    best = _em(y, wt, mu0.copy(), pi0.copy(), s0, mu0, np.full(len(mu0), n_mu), n_pi * pi0, s0, n_s, meas)
    nparam = 2 * len(mu0)
    bic_best = -2 * best[3] + nparam * np.log(max(wt.sum(), 2))
    if allow_extra and d.size >= 8:
        # seed an extra kind at the median of the points worst explained by the current fit
        mu, pi, s, _ = best
        tot = np.sqrt(s ** 2 + meas ** 2)
        z = np.min(np.abs(y[:, None] - mu[None]) / tot, 1)
        far = y[z > 2.5]
        if far.size >= 3:
            mu_e = np.append(mu0, np.median(far)); pi_e = np.append(pi0 * 0.9, 0.1)
            n_mu_e = np.append(np.full(len(mu0), n_mu), 0.0); a_e = np.append(n_pi * pi0, 0.5)
            cand = _em(y, wt, mu_e.copy(), pi_e / pi_e.sum(), s0, mu_e, n_mu_e, a_e, s0, n_s, meas)
            bic = -2 * cand[3] + (nparam + 2) * np.log(max(wt.sum(), 2))
            if bic < bic_best - 2:
                best, bic_best = cand, bic
    mu, pi, s, _ = best
    return [dict(weight=float(p), median_nm=float(np.exp(m)), sigma=float(s)) for m, p in zip(mu, pi)]


def estimate_quantiles(diams_nm, prior_kinds, weights=None, n=Q_DEFAULT, alpha=20.0, meas_rel=0.06, seed=0, **kw):
    """Dirichlet-process-style blend: the fitted parametric model carries alpha pseudo-tubes, the measurements N.
    Measurements enter as log-normal kernels of width meas_rel (their own noise), so the blend stays smooth."""
    kinds = fit(diams_nm, prior_kinds, weights, meas_rel=meas_rel, **kw)
    d = np.asarray(diams_nm, float)
    if d.size == 0 or not np.isfinite(alpha):
        return mixture_quantiles(kinds, n=n)
    wt = np.ones_like(d) if weights is None else np.asarray(weights, float)
    N = wt.sum()
    km = np.array([k["weight"] for k in kinds], float); km = km / km.sum() * alpha / (alpha + N)
    ke = wt / N * N / (alpha + N)
    w = np.concatenate([km, ke])
    med = np.concatenate([[k["median_nm"] for k in kinds], np.maximum(d, 0.3)])
    sig = np.concatenate([[k["sigma"] for k in kinds], np.full(d.size, 0.5 * np.log1p(meas_rel))])
    return _lognorm_mix_quantiles(w, med, sig, n)
