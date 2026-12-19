"""Shape and depth of a vacancy's shadow, noise and spread between sites: measured on the 60 development images, fully observed."""
import json, sys, numpy as np
from multiprocessing import Pool
from direct import *
def one(i):
    I, d = load(i); M = np.ones((N, N), bool); p = np.argwhere(M); v = I[M]; G = lattice(p, v); model, u, se, w = perfect(p, v, G); x = sites(G, u, se); Mod = model(p).reshape(N, N); R = I - Mod; h = match(x, d)
    q, r, ok = around(x); res = R[np.clip(q[..., 0], 0, N-1), np.clip(q[..., 1], 0, N-1)]; b = np.arange(0, 7.1, .5); prof = lambda k: np.array([res[k][(r[k] >= l) & (r[k] < l + .5) & ok[k]].mean() for l in b[:-1]])
    off = len(d) - (h >= 0).sum(); nse = np.diff(R, axis=0).std() / 2 ** .5
    return prof(h >= 0), prof(h < 0), off, len(d), nse, R.std(), np.linalg.norm(x[h >= 0] - d[h[h >= 0]], axis=1)
if __name__ == "__main__":
    tr, va, te = split()
    with Pool(8) as p: Q = p.map(one, tr)
    P1, P0 = np.mean([q[0] for q in Q], 0), np.mean([q[1] for q in Q], 0); r = np.arange(.25, 7, .5); print("vacancy shadow", P1.round(1)); print("other sites", P0.round(1)); print("defects not on a selenium site %d of %d" % (sum(q[2] for q in Q), sum(q[3] for q in Q)))
    from scipy.optimize import curve_fit
    (depth, width), _ = curve_fit(lambda r, a, w: -a * np.exp(-r ** 2 / 2 / w ** 2), r[:9], P1[:9] - P0[:9], (30, 2.7)); noise = float(np.mean([q[4] for q in Q])); D = np.concatenate([q[6] for q in Q]); print("depth %.1f width %.2f noise per pixel %.1f (residual %.1f); site to annotation distance median %.2f, 95%% %.2f px" % (depth, width, noise, np.mean([q[5] for q in Q]), np.median(D), np.quantile(D, .95)))
    par = dict(width=float(width), depth=float(depth), noise=noise, mean=1., sd=.3, sd0=.25, prior=.035); json.dump(par, open(ROOT / "outputs/1.25/par.json", "w"))
    global PAR; PAR = par
