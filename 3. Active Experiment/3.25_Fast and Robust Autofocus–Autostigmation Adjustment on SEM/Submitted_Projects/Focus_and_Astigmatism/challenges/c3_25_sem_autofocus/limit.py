"""How well do the images themselves agree with the expert's optimum? Uses ALL real images of a volume and the fitted beam
(so: a bound and an error model, never part of the controller)."""
import itertools, json
import numpy as np
from scipy.optimize import minimize
from sem_fastgym.oob_synth import _abc, _alpha
from spectra import BASIS, COUNT, RADIUS, NR, NA
import sem_fastgym, pathlib

FIT = json.loads((pathlib.Path(sem_fastgym.__file__).parent / "data/oob_beam_fits_v1.json").read_text())["fits"]
tot, allres = [], []
for v in sorted(FIT):
    z = np.load(f"../../outputs/3.25/tables/{v}.npz"); P, real, half = z["P"], z["real"], z["half"]
    idx = np.argwhere(real); D = (idx - half - 2).astype(float); p = P[real].astype(float)
    th, h = np.array(FIT[v]["theta"]), FIT[v]["h"]
    use = COUNT > 3
    N0 = np.quantile(p[:, RADIUS > .4].mean(1), .02)
    def resid(x, full=False):
        t = np.array([th[0] * np.exp(x[3]), th[1] * np.exp(x[4]), th[2] + x[5]])
        T = np.exp(-(_alpha(_abc(t, h, D - x[:3])) @ BASIS[:, use]))
        N = N0 * np.exp(x[6])
        s2 = (p[:, use] ** 2) * (2 / COUNT[use] + .05 ** 2)
        S = np.maximum(((T * (p[:, use] - N)) / s2).sum(0) / (T * T / s2).sum(0), 0)
        mu = S * T + N
        r = np.log(p[:, use] / mu)
        return (r, mu / N) if full else np.abs(r).clip(0, 1).mean()
    best = min((minimize(resid, np.r_[np.array(o, float), 0, 0, 0, 0], method="Nelder-Mead", options=dict(maxiter=500, initial_simplex=np.r_[np.array(o, float), 0, 0, 0, 0] + np.r_[np.zeros((1, 7)), np.diag([1, 1, 1, .3, .3, .2, -.1])])) for o in [(0, 0, 0)]), key=lambda s: s.fun)
    r, snr = resid(best.x, True)
    allres.append([np.sqrt(np.mean(np.square(r[:, (np.nonzero(use)[0] // NA) == k]).clip(0, 1))) if ((np.nonzero(use)[0] // NA) == k).any() else np.nan for k in range(NR)])
    tot.append(best.x)
    print(v, "opt-expert", np.round(best.x[:3], 2), "hit", (np.round(best.x[:3]) == 0).all(), "scale", np.round(np.exp(best.x[3:5]), 2), "dphi", round(np.degrees(best.x[5])), "loss0 %.3f loss %.3f" % (resid(np.r_[np.zeros(6), best.x[6]]), best.fun), flush=True)
tot = np.array(tot)
print("hits", np.mean([(np.round(t[:3]) == 0).all() for t in tot]), "rms", np.sqrt((tot[:, :3] ** 2).mean(0)))
print("res by radius", np.round(np.nanmedian(allres, 0), 2)); print("count", COUNT[::NA])
