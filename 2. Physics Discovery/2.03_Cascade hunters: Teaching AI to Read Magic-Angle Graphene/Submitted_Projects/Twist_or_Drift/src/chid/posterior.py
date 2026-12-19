"""From per-cascade chi^2 to a posterior over the 86 grid cascades, a near-hit-optimal point estimate and sigmas.

Prediction path only: reads fit results, never labels.
  p(c | data) ∝ prior(c) * sum_profile exp(-chi2[c, profile] / (2 tau))
tau = kappa * chi2_min / npix, with kappa chosen on labelled simulations (sim-tune, leave-one-cascade-out).

Decision: the score counts a near hit when |dtheta| <= 0.02, |deps| <= 1 and w0/w1 is equal. The Bayes-optimal
prediction maximises the posterior mass inside that box. Integer eps and grid theta dominate other real values
(they cover a superset of grid points). For w0/w1 = 0.7 or 0.9 the eps grid is 4, 6, 8, 10, so an odd eps covers two
grid values; it is chosen only when it increases the posterior near-hit probability (ties -> the MAP grid point).
"""
import numpy as np
from scipy.special import logsumexp
import cascade_hunters as ch

THETAS = np.round(np.arange(1.00, 1.1001, 0.02), 2)
EPSS = np.arange(4, 11, 1.0)
WS = (0.7, 0.8, 0.9)


def library():
    idx = ch.theory_index()
    names = sorted(r["name"] for r in idx)
    lab = {r["name"]: (r["theta"], r["eps"], r["w0w1"]) for r in idx}
    P = np.array([lab[n] for n in names])
    return names, P


KAPPA = 100.0   # chosen on sim-tune (leave-one-cascade-out calibration of p_near; near-hit rate flat for 1-100)


def log_post(chi2, names, npix, kappa=KAPPA, profiles=None, mode="sum"):
    """chi2: dict name -> dict profile -> value. Normalised log posterior over names (uniform prior).
    Temperature tau = kappa * chi2_min / npix: the residual variance per pixel of the best fit, inflated by kappa
    for correlated residuals (pink noise, background misfit, nearest-point rendering)."""
    profiles = profiles or list(next(iter(chi2.values())).keys())
    M = np.array([[chi2[n][p] for p in profiles] for n in names])      # (n_cas, n_prof)
    cmin = M.min()
    tau = kappa * max(cmin, 1e-12) / npix
    M = M - cmin
    if mode == "min":
        lp = -M.min(1) / (2 * tau)
    else:
        lp = logsumexp(-M / (2 * tau), axis=1)
    return lp - logsumexp(lp)


def near_matrix(P):
    """(n_candidates, n_cas) boolean: candidate prediction near-hits cascade."""
    cands = np.array([(t, e, w) for t in THETAS for e in EPSS for w in WS])
    near = ((np.abs(cands[:, None, 0] - P[None, :, 0]) <= 0.021) & (np.abs(cands[:, None, 1] - P[None, :, 1]) <= 1.0001)
            & (np.abs(cands[:, None, 2] - P[None, :, 2]) < 1e-6))
    exact = ((np.abs(cands[:, None, 0] - P[None, :, 0]) < 1e-6) & (np.abs(cands[:, None, 1] - P[None, :, 1]) < 1e-6)
             & (np.abs(cands[:, None, 2] - P[None, :, 2]) < 1e-6))
    return cands, near, exact


def decide(lp, P, cands, near, exact, rule="near"):
    p = np.exp(lp)
    if rule == "map":
        k = int(np.argmax(p))
        return P[k], float(near[:, k].any() and 1.0), p
    # primary: posterior near-hit probability; ties: exact-hit probability, then expected distance in grid units
    dist = (np.abs(cands[:, None, 0] - P[None, :, 0]) / 0.02 + np.abs(cands[:, None, 1] - P[None, :, 1])) @ p
    val = near.astype(float) @ p + 1e-6 * (exact.astype(float) @ p) - 1e-9 * dist
    i = int(np.argmax(val))
    return cands[i], float(near[i].astype(float) @ p), p


def sigmas(pred, p, P, mass=0.95, floor=(0.01, 0.5, 0.05)):
    """Smallest (theta_sigma, eps_sigma) with posterior mass >= `mass` inside |dtheta| <= 2 s_t, |deps| <= 2 s_e,
    keeping the ratio of the two box half-widths tied to the grid spacings (0.02 deg : 1). w0w1_sigma: posterior
    RMS deviation from the predicted w0/w1. Floors: 2 sigma = the near-hit box (0.02 deg, 1, one w0/w1 step);
    chosen on sim-tune leave-one-cascade-out, where posterior-only sigmas under-cover off-library truths."""
    dt = np.abs(P[:, 0] - pred[0]); de = np.abs(P[:, 1] - pred[1])
    u = np.maximum(dt / 0.02, de / 1.0)               # box size in grid units needed to include each cascade
    o = np.argsort(u)
    cm = np.cumsum(p[o])
    k = int(np.searchsorted(cm, mass - 1e-12))
    umax = u[o][min(k, len(o) - 1)]
    s_t = max(umax * 0.02 / 2, floor[0])
    s_e = max(umax * 1.0 / 2, floor[1])
    s_w = max(float(np.sqrt(p @ (P[:, 2] - pred[2]) ** 2)), floor[2])
    return s_t, s_e, s_w
