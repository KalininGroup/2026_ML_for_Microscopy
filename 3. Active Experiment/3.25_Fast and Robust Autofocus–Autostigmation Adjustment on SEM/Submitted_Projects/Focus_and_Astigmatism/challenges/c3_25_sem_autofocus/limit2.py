"""Like limit.py, with the bands that carry information and a blur exp(-(q)^(p/2)): p = 2 is the Gaussian beam of the kit."""
import json, pathlib, sys
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize
from sem_fastgym.oob_synth import _abc, _alpha
from spectra import BASIS, COUNT, NR, NA
import sem_fastgym
FIT = json.loads((pathlib.Path(sem_fastgym.__file__).parent / "data/oob_beam_fits_v1.json").read_text())["fits"]
R0, R1 = 6, 16
c = COUNT.reshape(NR, NA)
pool = lambda a: ((a * c)[..., ::2] + (a * c)[..., 1::2]) / (c[..., ::2] + c[..., 1::2])
B6 = pool(BASIS.reshape(3, NR, NA))[:, R0:R1].reshape(3, -1)


def one(v):
    z = np.load(f"../../outputs/3.25/tables/{v}.npz"); P, real, half = z["P"], z["real"], z["half"]
    D = (np.argwhere(real) - half - 2).astype(float); p = P[real].reshape(-1, NR, NA).astype(float)
    N0 = np.quantile((p[:, 17] * c[17]).sum(1) / c[17].sum(), .02) * .97
    y = np.log(pool(p)[:, R0:R1].reshape(len(p), -1))
    near = np.abs(D).sum(1) <= 6
    y, D = y[near], D[near]
    h = -1; th = np.array(FIT[v]["theta"]) if v != "vol_14" else np.array([.8, .4, np.radians(171)])
    if th[0] < 0: th = th * [-1, -1, 1]
    def f(x, full=False):
        t = np.array([th[0] * np.exp(x[3]), th[1] * np.exp(x[4]), th[2] + x[5]])
        q = np.maximum(_alpha(_abc(t, h, D - x[:3])) @ B6, 1e-9)
        T = np.exp(-q ** (np.exp(x[6]) / 2)); e = np.exp(y); w = 1 / e ** 2
        S = np.maximum((T * (e - N0) * w).sum(0) / (T * T * w).sum(0), 1e-3)
        r = y - np.log(S * T + N0)
        return (r, S / N0) if full else np.mean(np.minimum(np.abs(r), 1)) 
    out = []
    for fixed in (True, True):
        best = None
        for o in ((0, 0, 0), (.5, 0, 0)):
            x0 = np.r_[o, 0, 0, 0, 0 if not fixed else np.log(2)]
            st = np.diag([.7, .7, .7, .4, .4, .2, .3 if not fixed else 0])[:7 if not fixed else 6]
            g = f if not fixed else (lambda u: f(np.r_[u, np.log(2)]))
            n = 7 if not fixed else 6
            s = minimize(g, x0[:n], method="Nelder-Mead", options=dict(maxiter=900, initial_simplex=x0[:n] + np.r_[np.zeros((1, n)), st[:, :n]]))
            if best is None or s.fun < best.fun: best = s
        out.append(best)
    return v, out, th, [0., 0.]


if __name__ == "__main__":
    H, F, G = [], {}, {}
    with Pool(10) as pl:
        for v, (a, b), th, e in pl.imap(one, sorted(FIT)):
            H.append([np.abs(np.round(q.x[:3])).sum() == 0 for q in (a, b)]); t = b.x
            g = a.x; G[v] = [abs(th[0]) * np.exp(g[3]), abs(th[1]) * np.exp(g[4]), (th[2] + g[5] + (np.pi if th[1] < 0 else 0)) % (2 * np.pi)]
            F[v] = [th[0] * np.exp(t[3]), th[1] * np.exp(t[4]), th[2] + t[5], np.exp(0)]
            0 and print(v, "gauss", np.round(a.x[:3], 2), "%.3f" % a.fun, "| general", np.round(b.x[:3], 2), "%.3f" % b.fun, "p %.2f sz %.2f sa %.2f phi %.0f" % (F[v][3], F[v][0], F[v][1], np.degrees(F[v][2])), "err common %.2f all %.2f" % tuple(e), flush=True)
    print("hits", np.mean(H, 0)); json.dump(G, open("../../outputs/3.25/beam_gauss.json", "w"))
    for v in sorted(G): print(v, np.round([G[v][0], G[v][1], np.degrees(G[v][2])], 2))
