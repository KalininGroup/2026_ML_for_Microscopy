"""Challenge 3.7: find the 11 hidden parameters of an instrument from what it recorded, by making the same recordings on the twin until they agree to within the counting noise.
python twin.py mystery | check N WORKERS [SEED]      (check = instruments of ours with random hidden parameters, scored with the organisers' scorer)"""
import json, math, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares
K = "../../ext/TEM-view-hackathon-2026"; sys.path.insert(0, K + "/kit"); sys.path.insert(0, K + "/challenges/01-twin-vs-reality")
D = K + "/challenges/01-twin-vs-reality/data/mystery-A/"; OUT = "../../outputs/3.07/"
LIM = {k: v["allowed"] for k, v in json.load(open(D + "README.json"))["fit_these"].items()}; DF = (-150, -120, -90, -60, -30); _m = None; FREE = int(os.environ.get("FREE", 0)); SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 5000


def scope():
    global _m
    if _m is None: import temview_kit as tk; _m = tk.connect(); _m.base = _m.profile()
    return _m


def render(q, what=("tem", "diff", "stem")):
    """Noise-free recordings of an instrument with parameters q, each scaled to a mean of 200 counts per pixel, as the mystery data are."""
    m = scope(); m.set_profile({**m.base, **{k: float(v) for k, v in pair(q).items() if k not in ("dfS", "csS")}}); o = {}
    if "tem" in what:
        m.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=400); a = []
        for d in DF: m.set(defocus_nm=d); a.append(m.acquire()["image"])
        o["tem"] = np.stack(a)
    if "diff" in what: m.set(mode="diff", specimen="au", kV=200, corrector=False); o["diff"] = m.acquire()["pattern"][None]
    if "stem" in what: m.set(mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5); m.aberrations(Cs_um=float(q.get('csS', 5))); m.set(defocus_nm=float(q.get('dfS', 0))); o["stem"] = m.acquire()["image"][None]
    return {k: np.maximum(v.astype(float), 0) * 200 / v.mean((1, 2), keepdims=True) for k, v in o.items()}


def residual(sim, obs, smooth=0.):
    """Without smoothing: signed root of the Poisson deviance, i.e. maximum likelihood for counting noise (the square roots below are biased by a hair, which with 250 000 pixels moved convTEM by 3 %)."""
    if not smooth:
        m = np.maximum(sim, 1e-3); m = m * (obs.sum((1, 2)) / m.sum((1, 2)))[:, None, None]
        return np.sign(m - obs) * np.sqrt(np.maximum(2 * (np.where(obs > 0, obs * np.log(np.maximum(obs, 1e-9) / m), 0) - obs + m), 0))
    return roots(sim, obs, smooth)


def roots(sim, obs, smooth=0.):
    """Difference in units of the counting noise (square roots: noise 1/2 for every count). Brightness of each picture is free."""
    a, b = np.sqrt(sim + .375), np.sqrt(obs + .375)
    if smooth: a, b = (np.stack([gaussian_filter(v, smooth) for v in z]) for z in (a, b))
    return 2 * (a * ((a * b).sum((1, 2)) / (a * a).sum((1, 2)))[:, None, None] - b)


LIM2 = {**LIM, "t": (0., 1.), "dfS": (-8., 8.), "csS": (-30., 30.)}      # focus (nm) and leftover Cs (um) of the STEM image: the challenge does not state them. Fitted only with FREE=1: on instruments of ours this makes sourceSize worse


def pair(q):
    """t in 0-1 stands for the focal spread, from its lowest to its highest possible value, by moving Cc and dE together from their lowest to their highest allowed values."""
    return {**{k: v for k, v in q.items() if k != "t"}, "Cc": 1 + 2 * q["t"], "dE": .3 + .9 * q["t"]} if "t" in q else q


def clip(q): return {k: float(np.clip(v, *LIM2[k])) for k, v in q.items()}


def refine(q, names, obs, what, smooth=0., **kw):
    """Least squares on some of the parameters. SC = a step that matters for each."""
    SC = dict(CsUnc=.05, t=.05, convTEM=.015, magCal=.003, camLCal=.003, ellip=.003, ellipAng=5., sourceSize=.1, scanAspect=.003, scanShear=.2, dfS=.3, csS=2.); s = np.array([SC[k] for k in names]); lo, hi = np.array([LIM2[k] for k in names]).T
    def f(x): z = render({**q, **dict(zip(names, x * s))}, what); return np.concatenate([residual(z[w], obs[w], smooth).ravel() for w in what])
    r = least_squares(f, np.clip([q[k] for k in names], lo + 1e-6, hi - 1e-6) / s, bounds=(lo / s, hi / s), diff_step=kw.get("step", 3e-3), max_nfev=kw.get("n", 12), x_scale="jac", loss=kw.get("loss", "linear"))
    return {**q, **dict(zip(names, (r.x * s).tolist()))}, 2 * r.cost / len(r.fun), r


def best_of(grid, obs, what, smooth, keep): return sorted(grid, key=lambda q: np.mean(residual(render(clip(q), (what,))[what], obs[what], smooth) ** 2))[:keep]


def focal_spread(cc, de, kV=200.):
    """nm, rms; formula of the twin (js/profile.js). Only this combination enters an image at one voltage: Cc and dE cannot be told apart.
    dE is a full width (hence 2.355); dV/V = 1e-6 and dI/I = 0.5e-6 are assumed to be those of the default profile; relativistic factor included."""
    E = kV * 1e3; mc2 = 510998.95; return cc * 1e6 * (1 + E / mc2) / (1 + E / 2 / mc2) * np.sqrt((de / 2.355 / E) ** 2 + 1e-12 + 4 * .25e-12)


def split(spread, sd):
    """The pair (Cc, dE) with the best expected score, among all the pairs that give the measured spread (both uniform in their allowed range)."""
    c, e = np.meshgrid(np.linspace(*LIM["Cc"], 241), np.linspace(*LIM["dE"], 181), indexing="ij"); w = np.exp(-.5 * ((focal_spread(c, e) - spread) / max(sd, .01)) ** 2); w /= w.sum(); pc, pe = w.sum(1), w.sum(0); C, E = c[:, 0], e[0]
    sc = lambda v, p, tol: (np.exp(-np.abs(v[:, None] - v[None]) / tol) * p[None]).sum(1); a, b = sc(C, pc, .15), sc(E, pe, .08)
    return float(C[a.argmax()]), float(E[b.argmax()]), float(100 * a.max()), float(100 * b.max())


def solve(obs):
    """All from the recordings. Returns the profile values, their standard errors, and the mean square residual of each kind of recording (1 = only counting noise is left)."""
    q = dict({k: (a + b) / 2 for k, (a, b) in LIM.items()}, ellip=.02, t=.3)
    G = best_of([dict(q, camLCal=c, ellipAng=a) for c in np.arange(.9, 1.101, .01) for a in (-67.5, -22.5, 22.5, 67.5)], obs, "diff", 1.5, 3)
    R = [refine(refine(clip(g), ("camLCal", "ellip", "ellipAng"), obs, ("diff",), 1.5, loss="soft_l1")[0], ("camLCal", "ellip", "ellipAng"), obs, ("diff",)) for g in G]; q, *_ = min(R, key=lambda r: r[1]); d = min(R, key=lambda r: r[1])[2]
    G = best_of([dict(q, magCal=a, scanAspect=b, scanShear=c) for a in np.arange(.92, 1.081, .016) for b in (.96, .98, 1., 1.02, 1.04) for c in (-2.4, -1.2, 0., 1.2, 2.4)], obs, "stem", 2., 4); N = ("magCal", "sourceSize", "scanAspect", "scanShear")
    R = [refine(refine(clip(g), N, obs, ("stem",), 2.)[0], N, obs, ("stem",)) for g in G]; q, *_ = min(R, key=lambda r: r[1])
    G = best_of([dict(q, CsUnc=a, t=b) for a in np.arange(.8, 2.81, .1) for b in (.1, .5)], obs, "tem", 1., 3); N = ("CsUnc", "t", "convTEM", "magCal")
    R = [refine(refine(clip(g), N, obs, ("tem",), 1.)[0], N, obs, ("tem",)) for g in G]; q, *_ = min(R, key=lambda r: r[1])
    N = ("CsUnc", "t", "convTEM", "magCal", "sourceSize", "scanAspect", "scanShear") + (("dfS", "csS") if FREE else ()); q, _, r = refine({**q, "dfS": .3 * FREE, "csS": 5. + FREE}, N, obs, ("tem", "stem"), n=25)
    SC = dict(CsUnc=.05, t=.05, convTEM=.015, magCal=.003, sourceSize=.1, scanAspect=.003, scanShear=.2, dfS=.3, csS=2.); sd = dict(zip(N, np.sqrt(np.diag(np.linalg.pinv(r.jac.T @ r.jac))) * [SC[k] for k in N])); sd.update(zip(("camLCal", "ellip", "ellipAng"), np.sqrt(np.diag(np.linalg.pinv(d.jac.T @ d.jac))) * [.003, .003, 5.]))
    z = render(q); fit = {w: float(np.mean(residual(z[w], obs[w]) ** 2)) for w in z}; fs = lambda t: float(focal_spread(1 + 2 * t, .3 + .9 * t)); f = fs(q["t"]); e = abs(fs(q["t"] + sd["t"]) - f); c, de, pc, pe = split(f, e)
    n = {k: q.pop(k) for k in ("dfS", "csS")}; del q["t"]; return {**q, "Cc": c, "dE": de}, dict(stem_focus_nm=n["dfS"], stem_Cs_um=n["csS"], sd=sd, fit=fit, focal_spread=float(f), focal_spread_sd=float(e), expected=dict(Cc=pc, dE=pe))


def case(i):
    from score_profile import score
    rng = np.random.default_rng(SEED + i); truth = {k: float(rng.uniform(*v)) for k, v in LIM.items()}; obs = {k: rng.poisson(v).astype(float) for k, v in render(truth).items()}; t = time.time(); q, info = solve(obs); s = score(q, truth)
    return dict(i=i, truth=truth, mine=q, info=info, score=s, true_spread=float(focal_spread(truth["Cc"], truth["dE"])), sec=time.time() - t)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        with Pool(int(sys.argv[3])) as p:
            R = []
            for r in p.imap_unordered(case, range(int(sys.argv[2]))): R.append(r); print(r["i"], "score", r["score"]["total"], r["score"]["per_parameter"], "| spread %.2f +- %.2f true %.2f nm, convTEM %.4f +- %.4f true %.4f" % (r["info"]["focal_spread"], r["info"]["focal_spread_sd"], r["true_spread"], r["mine"]["convTEM"], r["info"]["sd"]["convTEM"], r["truth"]["convTEM"]), {k: round(v, 3) for k, v in r["info"]["fit"].items()}, "%.0f s" % r["sec"], flush=True)
        json.dump(R, open(OUT + f"check_{SEED}.json", "w")); print("MEAN", np.mean([r["score"]["total"] for r in R]).round(1), "worst", min(r["score"]["total"] for r in R), {k: round(float(np.mean([r["score"]["per_parameter"][k] for r in R])), 1) for k in LIM})
    else:
        obs = dict(tem=np.load(D + "tem_focal_series.npz")["images"], diff=np.load(D + "diffraction_au.npz")["pattern"][None], stem=np.load(D + "stem_haadf_sto.npz")["image"][None]); obs = {k: v.astype(float) for k, v in obs.items()}; q, info = solve(obs)
        for k in LIM: print(f"{k:11s}{q[k]:9.4f}  +- {info['sd'].get(k, np.nan):.4f}")
        print(json.dumps({k: v for k, v in info.items() if k != "sd"}, indent=1)); json.dump(dict(values=q, info=info), open(OUT + f"mystery-A{'_free' * FREE}.json", "w"), indent=1); json.dump({**scope().base, "name": "Twin of mystery-A", **{k: round(v, 5) for k, v in q.items()}}, open(OUT + f"mystery-A{'_free' * FREE}.profile.json", "w"), indent=1); print("written, not submitted")
