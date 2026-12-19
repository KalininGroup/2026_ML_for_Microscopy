"""From measured objects to the diameter distribution: tempered sequential Monte Carlo over the prior of prior.py.

An object (single tube or bundle) gives y = mean ln d of its tubes, n = number of tubes, tau = error of y. An object of
component c is met with a rate ~ share_c / (tubes per object)_c x detection_c: the score counts tubes, the microscope
meets objects, and thin tubes are both bundled and harder to see."""
import numpy as np
from scipy.special import logsumexp
from prior import components, estimate, quantiles

LOW, HIGH = dict(m2=.38, w2=.15, s=.07, f=.05), dict(m2=19., w2=.45, s=.4, f=.55)
P_TWO = .28


def bundling(m, outer_dw):
    """(share of objects that are bundles, mean tubes of a bundle) per component, averages over train/."""
    thin = m < (3. if outer_dw else 2.2)
    pb = np.where(thin, .31 if outer_dw else .60, np.where(m < 6, .15, 0.))
    return pb, np.where(thin, 2.0 if outer_dw else 5.5, 3.0)


# Measured on train/ with check_survey.py and check_measures.py (ln of the diameter in nm on the first row of each table)
_D = np.log([.45, .75, 1.1, 1.55, 2.2])
def seen_single(m): return np.interp(np.log(m), _D, [.1, .1, .24, .62, .68])     # share of single tubes the survey finds
def bundle_bias(m): return np.interp(np.log(m), _D, [.72, .6, .18, -.05, -.03])   # bundles of very thin tubes read too thick
SEEN_BUNDLE, SD_BUNDLE, READ_AS_BUNDLE, FALSE_BUNDLE = .7, .4, .75, .02


def log_prior(p, log, slack):
    z = np.log(p["m1"] / (.85 * log[0]))
    g = lambda sd: np.exp(-.5 * (z / sd) ** 2) / sd
    lp = np.log(slack[0] * g(slack[1]) + (1 - slack[0]) * g(slack[2]) + 1e-300)
    for k in LOW:
        lp = np.where((p[k] < LOW[k]) | (p[k] > HIGH[k]), -np.inf, lp) if k not in ("m2", "w2") or p["w2"].any() else lp
    return lp


def log_lik(p, y, n, tau, detect, eps=.03):
    w, m = components(p)
    lm, s = np.log(m), p["s"][:, None, None]
    per, ln = [], []
    for c in range(4):
        pb, size = bundling(m[:, c], c % 2)
        per.append(1 - pb + pb * size)
        many = pb * (1 - 1 / size)  # geometric bundle size; a "bundle" of one is a single tube
        ln.append(np.stack([(1 - many) * detect(m[:, c]), many * SEEN_BUNDLE], 1))
    R = (w / np.stack(per, 1))[:, None] * np.stack(ln, 2)   # rate of singles and of bundles that are seen, per component
    R = R / R.sum((1, 2), keepdims=True); b = n > 1.5
    def gauss(mean, var): return -.5 * (y[None, :, None] - mean[:, None]) ** 2 / var - .5 * np.log(2 * np.pi * var)
    one = gauss(lm, s ** 2 + tau[None, :, None] ** 2) + np.log(R[:, 0] + 1e-12)[:, None] + np.log(np.where(b, FALSE_BUNDLE, 1 - FALSE_BUNDLE))[None, :, None]
    two = gauss(lm + bundle_bias(m), s ** 2 / 3 + SD_BUNDLE ** 2) + np.log(R[:, 1] + 1e-12)[:, None] + np.log(np.where(b, READ_AS_BUNDLE, 1 - READ_AS_BUNDLE))[None, :, None]
    return np.logaddexp(logsumexp(np.logaddexp(one, two), 2) + np.log(1 - eps), np.log(eps / 4.2) - 3).sum(1)


def smc(y, n, tau, log, rng, two, detect, slack, k=1500):
    u = lambda a: rng.uniform(LOW[a], HIGH[a], k)
    p = dict(m1=.85 * log[0] * np.exp(np.where(rng.random(k) < slack[0], slack[1], slack[2]) * rng.standard_normal(k)),
             m2=np.exp(rng.uniform(np.log(LOW["m2"]), np.log(HIGH["m2"]), k)), w2=u("w2") * two, s=u("s"), f=u("f"))
    ll, beta, logz = log_lik(p, y, n, tau, detect), 0., 0.
    while beta < 1:
        lo, hi = beta, 1.
        for _ in range(30):  # next temperature: effective sample size of one half
            mid = (lo + hi) / 2
            a = (mid - beta) * ll
            lo, hi = (mid, hi) if 2 * logsumexp(a) - logsumexp(2 * a) > np.log(k / 2) else (lo, mid)
        new = 1. if hi > .9999 else max(lo, beta + 1e-5)
        a = (new - beta) * ll
        logz += logsumexp(a) - np.log(k)
        i = rng.choice(k, k, p=np.exp(a - logsumexp(a)))
        p, ll, beta = {q: v[i] for q, v in p.items()}, ll[i], new
        lpr = log_prior(p, log, slack)
        for step in range(6):
            sc = (.8, .3, .1)[step % 3]
            q = dict(p)
            for a in ("m1", "m2"):
                q[a] = p[a] * np.exp(sc * max(np.log(p[a]).std(), .004) * rng.standard_normal(k))
            for a in ("w2", "s", "f"):
                q[a] = p[a] + sc * max(p[a].std(), .003) * rng.standard_normal(k) * (two if a == "w2" else 1)
            lq = log_prior(q, log, slack)
            ok = np.isfinite(lq)
            l2 = np.full(k, -np.inf)
            if ok.any():
                l2[ok] = log_lik({a: v[ok] for a, v in q.items()}, y, n, tau, detect)
            acc = np.log(rng.random(k)) < np.where(ok, beta * (l2 - ll) + lq - lpr, -np.inf)
            p = {a: np.where(acc, q[a], p[a]) for a in p}
            ll, lpr = np.where(acc, l2, ll), np.where(acc, lq, lpr)
    return p, logz


def posterior(y, n, tau, log, rng, detect=seen_single, slack=(.8, .02, .35)):
    """Estimated diameters (nm, quantiles) and a small summary."""
    y, n, tau = (np.asarray(v, float) for v in (y, n, tau))
    if len(y) == 0:
        from prior import draw
        return estimate(quantiles(draw(log, 4000, rng, slack), rng)), {}
    one, z1 = smc(y, n, tau, log, rng, 0, detect, slack)
    two, z2 = smc(y, n, tau, log, rng, 1, detect, slack)
    pt = 1 / (1 + np.exp(np.clip(z1 - z2, -50, 50)) * (1 - P_TWO) / P_TWO)
    q = np.concatenate([quantiles(one, rng), quantiles(two, rng)])
    w = np.concatenate([np.full(len(one["s"]), 1 - pt), np.full(len(two["s"]), pt)])
    b = two if pt > .5 else one
    return estimate(q, w), dict(p_two=float(pt), **{k: float(np.median(v)) for k, v in b.items()})
