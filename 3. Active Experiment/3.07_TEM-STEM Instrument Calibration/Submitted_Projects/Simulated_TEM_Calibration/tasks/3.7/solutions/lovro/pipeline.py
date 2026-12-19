"""Challenge 3.7 / TEM-view challenge 1, track A: recover the hidden instrument profile by simulation matching.

Every acquisition of the twin is deterministic (same specimen, same region), so we fit in IMAGE space:
render the same acquisition with trial parameters and maximise the Pearson correlation with the data.
Three independent sub-fits:
  TEM focal series (5 images)  -> magCal, CsUnc, focal spread (Cc*dE combination), convTEM
  Au diffraction pattern       -> camLCal, ellip, ellipAng
  HAADF-STEM of SrTiO3         -> magCal (check), sourceSize, scanAspect, scanShear
Cc and dE enter the twin only through the focal spread Delta = Cc*rel*sqrt((dE/2.355/E)^2 + dVV^2 + 4 dII^2),
so only that combination is identifiable; we pick the point on the Delta-curve that maximises the expected score
under a uniform prior over the allowed ranges (see choose_cc_de).
"""
import json, sys, time
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import gaussian_filter
from env import tk

MC2 = 510998.95


def focal_spread(Cc, dE, kV=200, dVV=1e-6, dII=0.5e-6):
    E = kV * 1e3; rel = (1 + E / MC2) / (1 + E / (2 * MC2)); sE = dE / 2.355 / E
    return Cc * 1e7 * rel * np.sqrt(sE ** 2 + dVV ** 2 + 4 * dII ** 2)


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


class Fitter:
    def __init__(self, tem=None):
        self.tem = tem or tk.connect()
        self.base = self.tem.profile()
        self.nev = 0

    def _sim(self, pr, **settings):
        self.nev += 1
        self.tem.set_profile(pr)
        self.tem.set(**settings)
        return self.tem.acquire().arrays

    # ---------------- TEM focal series
    def tem_series(self, pr, dfs):
        out = []
        self.tem.set_profile(pr)
        self.tem.set(mode="tem", specimen="au", kV=200, corrector=False, fov_nm=20, dose=400)
        for df in dfs:
            self.tem.set(defocus_nm=float(df)); out.append(self.tem.acquire().arrays["image"]); self.nev += 1
        return out

    def fit_tem(self, imgs, dfs, mag0=None):
        base = {**self.base, "corrector": False, "dE": 0.7}

        def cost(x):
            m, cs, cc, conv = x
            try:
                sims = self.tem_series({**base, "magCal": m, "CsUnc": cs, "Cc": cc, "convTEM": conv}, dfs)
            except Exception:
                return 10.0
            return -np.mean([corr(s, d) for s, d in zip(sims, imgs)])

        # coarse: magCal (the specimen must line up first), then Cs, then the rest
        ms = np.arange(0.92, 1.0801, 0.0025) if mag0 is None else [mag0]
        m0 = min(ms, key=lambda m: cost([m, 1.8, 1.8, 0.09]))
        cs0 = min(np.arange(0.8, 2.81, 0.1), key=lambda c: cost([m0, c, 1.8, 0.09]))
        cc0 = min(np.arange(0.6, 4.01, 0.2), key=lambda c: cost([m0, cs0, c, 0.09]))
        cv0 = min(np.arange(0.03, 0.151, 0.01), key=lambda c: cost([m0, cs0, cc0, c]))
        x0 = np.array([m0, cs0, cc0, cv0]); st = np.array([0.003, 0.05, 0.15, 0.01])
        r = minimize(cost, x0, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8, maxiter=1500,
                     initial_simplex=np.vstack([x0] + [x0 + np.eye(4)[i] * st[i] for i in range(4)])))
        m, cs, cc, conv = r.x
        best = (r.fun, cc, conv)
        # convTEM and the focal spread trade off in a long, flat valley: profile over convTEM with Cc re-optimised
        from scipy.optimize import minimize_scalar
        prof = []
        for cv in np.arange(0.03, 0.1501, 0.0075):
            rr = minimize_scalar(lambda c_: cost([m, cs, c_, cv]), bounds=(0.2, 8.0), method="bounded", options=dict(xatol=1e-4))
            prof.append((cv, rr.fun, rr.x))
            if rr.fun < best[0]: best = (rr.fun, rr.x, cv)
        x0 = np.array([m, cs, best[1], best[2]]); st = np.array([0.0005, 0.005, 0.03, 0.004])
        r2 = minimize(cost, x0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=800,
                      initial_simplex=np.vstack([x0] + [x0 + np.eye(4)[i] * st[i] for i in range(4)])))
        if r2.fun < best[0]:
            m, cs, cc, conv = r2.x; fun = r2.fun
        else:
            cc, conv, fun = best[1], best[2], best[0]
        return dict(magCal=m, CsUnc=cs, focal_spread_A=focal_spread(cc, 0.7), convTEM=conv, corr=-fun,
                    conv_profile=[[float(a), float(-b)] for a, b, _ in prof])

    # ---------------- diffraction
    def fit_diff(self, pat):
        base = {**self.base, "corrector": False}
        prep = lambda P: (lambda L: L - gaussian_filter(L, 6))(np.log1p(np.clip(P, 0, None) * (200.0 / P.mean())))
        yy, xx = np.indices(pat.shape); rr = np.hypot(yy - 128, xx - 128); M = (rr > 12) & (rr < 126)
        Dp = prep(pat)[M]

        def cost(x):
            c, e, a = x
            try:
                P = self._sim({**base, "camLCal": float(c), "ellip": float(abs(e)), "ellipAng": float(a)},
                              mode="diff", specimen="au", kV=200, camera_length_mm=1000, dose=400)["pattern"]
            except Exception:
                return 10.0
            return -corr(prep(P)[M], Dp)

        c0 = min(np.arange(0.9, 1.1001, 0.005), key=lambda c: cost([c, 0, 0]))
        best = None
        for a0 in (-60, 0, 60):
            x0 = np.array([c0, 0.01, a0])
            r = minimize(cost, x0, method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8, maxiter=600,
                         initial_simplex=[x0, x0 + [0.01, 0, 0], x0 + [0, 0.01, 0], x0 + [0, 0, 30]]))
            if best is None or r.fun < best.fun: best = r
        c, e, a = best.x
        if e < 0: e = -e
        a = (a + 90) % 180 - 90
        return dict(camLCal=c, ellip=e, ellipAng=a, corr=-best.fun)

    # ---------------- STEM
    def fit_stem(self, img, camLCal=1.0, ellip=0.0, ellipAng=0.0):
        base = {**self.base, "corrector": True, "camLCal": camLCal, "ellip": ellip, "ellipAng": ellipAng}

        def cost(x):
            m, ss, asp, sh = x
            try:
                I = self._sim({**base, "magCal": float(m), "sourceSize": float(ss), "scanAspect": float(asp), "scanShear": float(sh)},
                              mode="stem", specimen="sto", kV=200, corrector=True, fov_nm=5, convergence_mrad=22, dose=400, detector="haadf")["image"]
            except Exception:
                return 10.0
            return -corr(I, img)

        # coarse grid on the geometric parameters (these decide whether the lattice lines up)
        g = [(m, a, s) for m in np.arange(0.92, 1.0801, 0.01) for a in np.arange(0.95, 1.0501, 0.01) for s in (-2.5, -1.25, 0, 1.25, 2.5)]
        m0, a0, s0 = min(g, key=lambda t: cost([t[0], 0.9, t[1], t[2]]))
        best = None
        for ss0 in (0.6, 1.1):
            x0 = np.array([m0, ss0, a0, s0]); st = np.array([0.005, 0.2, 0.005, 0.5])
            r = minimize(cost, x0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-9, maxiter=1500,
                         initial_simplex=np.vstack([x0] + [x0 + np.eye(4)[i] * st[i] for i in range(4)])))
            if best is None or r.fun < best.fun: best = r
        m, ss, asp, sh = best.x
        return dict(magCal=m, sourceSize=ss, scanAspect=asp, scanShear=sh, corr=-best.fun)


def choose_cc_de(D, n=2_000_000, seed=0, rel_tol=0.01):
    """Cc and dE only enter as the focal spread D. Under a uniform prior on the allowed box, take the point on the
    D-curve that maximises the expected sum of the two per-parameter scores."""
    rng = np.random.default_rng(seed)
    Cc = rng.uniform(1, 3, n); dE = rng.uniform(0.3, 1.2, n)
    k = np.abs(focal_spread(Cc, dE) / D - 1) < rel_tol
    c, e = Cc[k], dE[k]
    best = None
    for ee in np.linspace(0.3, 1.2, 361):
        cc = D / focal_spread(1.0, ee)
        if not (1.0 <= cc <= 3.0): continue
        s = (np.exp(-np.abs(c - cc) / 0.15) + np.exp(-np.abs(e - ee) / 0.08)).mean() * 50
        if best is None or s > best[0]: best = (s, cc, ee)
    if best is None or not len(c):  # D outside what the allowed box can produce: take the closest corner of the box
        cands = [(abs(focal_spread(cc, ee) / D - 1), cc, ee) for cc in (1.0, 3.0) for ee in (0.3, 1.2)]
        _, cc, ee = min(cands)
        return dict(Cc=cc, dE=ee, expected_pair_score=float('nan'), Cc_range=[cc, cc], dE_range=[ee, ee])
    return dict(Cc=best[1], dE=best[2], expected_pair_score=best[0], Cc_range=[float(c.min()), float(c.max())], dE_range=[float(e.min()), float(e.max())])


def run(data_dir, out_json, fitter=None):
    f = fitter or Fitter()
    t = time.time()
    s = np.load(f"{data_dir}/tem_focal_series.npz")
    rt = f.fit_tem(s["images"], s["defocus_nm_nominal"])
    rd = f.fit_diff(np.load(f"{data_dir}/diffraction_au.npz")["pattern"])
    rs = f.fit_stem(np.load(f"{data_dir}/stem_haadf_sto.npz")["image"], rd["camLCal"], rd["ellip"], rd["ellipAng"])
    ce = choose_cc_de(rt["focal_spread_A"])
    mag = 0.5 * (rt["magCal"] + rs["magCal"])
    prof = {**f.base, "name": "Fitted twin of " + data_dir.rstrip('/').split('/')[-1], "corrector": False,
            "CsUnc": rt["CsUnc"], "Cc": ce["Cc"], "dE": ce["dE"], "convTEM": rt["convTEM"], "magCal": mag,
            "camLCal": rd["camLCal"], "ellip": rd["ellip"], "ellipAng": rd["ellipAng"],
            "sourceSize": rs["sourceSize"], "scanAspect": rs["scanAspect"], "scanShear": rs["scanShear"]}
    prof = {k: (float(f'{float(v):.7g}') if isinstance(v, (float, np.floating)) else v) for k, v in prof.items()}  # significant digits: dII = 5e-7 must survive
    diag = dict(tem=rt, diffraction=rd, stem=rs, cc_de=ce, evaluations=f.nev, seconds=round(time.time() - t, 1))
    json.dump(prof, open(out_json, "w"), indent=1)
    json.dump(diag, open(out_json.replace(".json", ".diag.json"), "w"), indent=1, default=float)
    return prof, diag


if __name__ == "__main__":
    p, d = run(sys.argv[1], sys.argv[2])
    print(json.dumps(d, indent=1, default=float))
