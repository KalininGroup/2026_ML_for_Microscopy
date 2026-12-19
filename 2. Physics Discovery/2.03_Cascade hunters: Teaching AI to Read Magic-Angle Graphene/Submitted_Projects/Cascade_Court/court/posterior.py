"""From profile log-evidence to a calibrated posterior over the 86 grid cascades, and to the challenge's answer.

p(c | map) is proportional to exp(L_c / T). One number, the temperature T, is set on fresh pseudo-experiments drawn
from the official generator (never on dev or test): maximum likelihood of the true cascade, but never sharper than
the rule of three allows when the calibration set shows no error. The grid is discrete, so these are posterior
model probabilities over grid points.

The answer is a Bayes decision for the challenge's own loss: the point (theta, eps, w0/w1) that maximises the
posterior probability of a near hit (|dtheta| <= 0.02 deg, |deps| <= 1, same w0/w1), plus 0.1 x the probability of
an exact hit as a tie-breaker. When the posterior is sure, this is the most probable grid cascade. Each sigma is the
posterior root-mean-square distance of that parameter from the answer given.
"""
import numpy as np
from scipy.optimize import minimize_scalar

NEAR_T, NEAR_E = 0.021, 1.0001     # tolerances of cascade_hunters.score


def posterior(L, T):
    L = np.asarray(L, float)
    z = np.where(np.isfinite(L), (L - np.nanmax(L[np.isfinite(L)])) / T, -np.inf)
    p = np.exp(z)
    return p / p.sum()


def fit_temperature(Ls, truth_idx, bounds=(0.05, 200.0)):
    """Temperature maximising sum log p(true cascade); Ls: list of evidence vectors."""
    def nll(logT):
        T = np.exp(logT)
        return -sum(np.log(posterior(L, T)[t] + 1e-300) for L, t in zip(Ls, truth_idx))
    r = minimize_scalar(nll, bounds=np.log(bounds), method="bounded")
    return float(np.exp(r.x)), float(r.fun)


def temperature_rule_of_three(Ls, truth_idx, bounds=(0.05, 500.0)):
    """Most cautious temperature the calibration set allows when it shows no error: the mean stated probability of the
    top cascade equals 1 - 3/n, the 95 % lower confidence bound on accuracy after n successes in n (rule of three)."""
    n = len(Ls)
    target = 1.0 - 3.0 / n
    def mean_pmax(T):
        return float(np.mean([posterior(L, T).max() for L in Ls]))
    lo, hi = np.log(bounds[0]), np.log(bounds[1])
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if mean_pmax(np.exp(mid)) > target:
            lo = mid
        else:
            hi = mid
    return float(np.exp(0.5 * (lo + hi))), target


def calibrate(Ls, truth_idx):
    """Temperature: maximum likelihood of the true cascade, but never sharper than the rule of three allows."""
    T_ml, nll = fit_temperature(Ls, truth_idx)
    T_r3, target = temperature_rule_of_three(Ls, truth_idx)
    acc = float(np.mean([int(np.nanargmax(L)) == t for L, t in zip(Ls, truth_idx)]))
    return dict(T=max(T_ml, T_r3), T_ml=T_ml, nll=nll, T_rule3=T_r3, target_mean_pmax=target, accuracy=acc, n=len(Ls))


def summarize(p, labels, center=None):
    """Posterior means, and the posterior root-mean-square distance of each parameter from the reported point
    (center; default: the mean). That RMS distance is the uncertainty of the answer actually given."""
    th, ep, ww = labels.T
    m = lambda x: float((p * x).sum())
    c = (m(th), m(ep), m(ww)) if center is None else center
    r = lambda x, x0: float(np.sqrt(max((p * (x - x0) ** 2).sum(), 0.0)))
    return dict(theta_mean=m(th), eps_mean=m(ep), w0w1_mean=m(ww),
                theta_sigma=r(th, c[0]), eps_sigma=r(ep, c[1]), w0w1_sigma=r(ww, c[2]))


def decide(p, labels, lam=0.1):
    """Answer maximising P(near hit) + lam * P(exact hit) under the posterior.

    The near hit is the challenge's score; the small exact-hit term keeps the most probable grid point whenever the
    posterior is confident, and lets the answer move between grid points (e.g. eps = 7 between 6 and 8) only when
    that buys real near-hit probability."""
    th, ep, ww = labels.T
    cand_t = np.round(np.arange(th.min(), th.max() + 1e-9, 0.005), 4)
    cand_e = np.round(np.arange(ep.min(), ep.max() + 1e-9, 0.25), 3)
    best = (-1.0, None, 0.0, 0.0)
    for w in np.unique(ww):
        mw = (np.abs(ww - w) < 1e-6).astype(float)
        if not mw.any():
            continue
        nt = (np.abs(th[None, :] - cand_t[:, None]) <= NEAR_T).astype(float)
        ne = (np.abs(ep[None, :] - cand_e[:, None]) <= NEAR_E).astype(float)
        Pn = np.einsum("tc,ec,c->te", nt, ne, p * mw)
        xt = (np.abs(th[None, :] - cand_t[:, None]) < 1e-6).astype(float)
        xe = (np.abs(ep[None, :] - cand_e[:, None]) < 1e-6).astype(float)
        Px = np.einsum("tc,ec,c->te", xt, xe, p * mw)
        obj = Pn + lam * Px
        i, j = np.unravel_index(np.argmax(obj), obj.shape)
        if obj[i, j] > best[0] + 1e-12:
            best = (float(obj[i, j]), (float(cand_t[i]), float(cand_e[j]), float(w)), float(Pn[i, j]), float(Px[i, j]))
    imap = int(np.argmax(p))
    (t, e, w), p_near, p_exact = best[1], best[2], best[3]
    hedged = not (abs(t - labels[imap][0]) < 1e-6 and abs(e - labels[imap][1]) < 1e-6 and abs(w - labels[imap][2]) < 1e-6)
    return dict(theta=t, eps=e, w0w1=w, p_near=p_near, p_exact=p_exact, p_map=float(p[imap]), map_index=imap, hedged=hedged)
