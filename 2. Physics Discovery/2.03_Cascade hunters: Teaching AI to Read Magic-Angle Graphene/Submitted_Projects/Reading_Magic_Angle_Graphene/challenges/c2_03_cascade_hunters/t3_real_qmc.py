"""Task 3, check of the solver bias on the real maps themselves: does the accurate theory (QMC reference, same model, parameters 1.05 / 6 / 0.8) describe a real map
better than the best of the 86 IPT cascades? And does the QMC reference with 0.15 % strain do better than the one without? Whole-map fit of fit.py, unchanged;
the candidates are the three IPT cascades that real.py ranked first for that map, and the QMC references (the strained one also mirrored, nu -> -nu and E -> -E:
the sign of the asymmetry that strain gives is not known for a sample).
python t3_real_qmc.py WORKERS -> results/t3_real_qmc.json, printed table"""
import json, sys
import numpy as np
import fit, real, t3
from cascade_hunters._pseudoexp import TheoryCascade

PANELS = [("wong2020", "fig1c_low_res", 75), ("oh2021", "fig1c", 40)]
flip = lambda c: TheoryCascade(-c.w[::-1], -c.nu[::-1], c.Af[::-1, ::-1], c.Ac[::-1, ::-1], dict(c.meta))
QMC = {"QMC no strain": lambda: t3.qmc_cascade(2), "QMC 0.15 % strain": lambda: t3.qmc_cascade(3), "QMC 0.15 % strain, mirrored": lambda: flip(t3.qmc_cascade(3)), "QMC no strain, 46 K": lambda: t3.qmc_cascade(6)}


def one(a):
    c0, name, g, e, b = a; c, e, g = fit.Fit(name, D, V, G).run(g, e, b); return dict(name=name, cost=float(c), e=np.asarray(e).tolist(), g=np.asarray(g).tolist())


if __name__ == "__main__":
    from multiprocessing import get_context
    old = json.load(open(t3.OUT / "real.json")); out = []
    for ds, pan, bmax in PANELS:
        D, V, G = real.panel(ds, pan, bmax, "all"); ipt = [r["name"] for r in next(o for o in old if (o["ds"], o["panel"], o["part"]) == (ds, pan, "all"))["fits"][:3]]
        C = {**{n: (lambda n=n: fit.load_theory(n)) for n in ipt}, **QMC}; fit.TH.clear(); fit.IX = [dict(name=n) for n in C]
        for n, make in C.items():
            c = make(); k = abs(c.w) < 130; w = c.w[k]; B = [fit.broaden(c.Af + fit.RC * c.Ac, c.w, *b)[:, k] for b in fit.BLUR]
            fit.TH[n] = (c, [np.stack([np.array([np.interp(V - s, w, q) for q in b]) for s in fit.SHIFT], 1).astype(np.float32) for b in B])
        with get_context("fork").Pool(int(sys.argv[1])) as p: R = p.map(one, fit.coarse(D, V, G), chunksize=1)
        f = real.flat(D, V); out.append(dict(ds=ds, panel=pan, flat=f, fits=R)); print(f"{ds} {pan}: residual with no dependence on filling {f:.3f}")
        for r in sorted(R, key=lambda r: r["cost"]): print(f"   {r['name']:32s} residual {r['cost']:.3f} | temperature {r['e'][1]:.1f} K, extra blur {r['e'][3]:.1f} meV, gate zero {r['g'][0]:+.2f} V, {r['g'][1]:.2f} V per electron (nominal 9.5)")
    json.dump(out, open(t3.OUT / "t3_real_qmc.json", "w"))
