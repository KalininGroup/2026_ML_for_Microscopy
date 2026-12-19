"""Task 3, step 1: the solver bias seen by our whole-map fit. The QMC reference spectra (known parameters, t3.QMC_TRUE) go through the kit's
instrument model (same profiles and levels as the scored task, our own seeds) and then through fit.py, unchanged. If IPT were exact, the fit
would return the grid points next to the truth with the residual it has on IPT maps; how far it moves is the systematic error of every
parameter that the fit reads off a real map. Controls: the two IPT grid points next to the truth, through the same path.
python t3_bias.py WORKERS -> results/t3_bias_fit.json"""
import json, sys
import numpy as np
import fit, t3
from cascade_hunters._pseudoexp import make_pseudo, Grid
from cascade_hunters._pseudo_set import params_for, PROFILES, LEVELS

SOURCES = {"qmc2 (no strain)": lambda: t3.qmc_cascade(2), "qmc3 (0.15 % strain)": lambda: t3.qmc_cascade(3),
           "ipt 1.04/6/0.8 (control)": lambda: fit.load_theory("th1.04_xi10_eps6"), "ipt 1.06/6/0.8 (control)": lambda: fit.load_theory("th1.06_xi10_eps6")}
N = {"qmc2 (no strain)": 12, "qmc3 (0.15 % strain)": 12, "ipt 1.04/6/0.8 (control)": 3, "ipt 1.06/6/0.8 (control)": 3}


def job(a):
    src, i = a; r = np.random.default_rng(20_000 + i); lev = ("easy", "medium", "hard")[i % 3]; prof = list(PROFILES)[(i // 3) % 4]
    pe = make_pseudo(SOURCES[src](), params_for(PROFILES[prof], LEVELS[lev], r, jitter=(.7, 1.3)), Grid.like("wong2020-low"), r, max_nu_gap=.151)
    s = fit.solve(np.asarray(pe["didv"], float), pe["bias"], pe["gate"]); return dict(source=src, i=i, level=lev, profile=prof, fits=s)


if __name__ == "__main__":
    from multiprocessing import get_context
    fit.prepare()
    with get_context("fork").Pool(int(sys.argv[1])) as p: R = p.map(job, [(s, i) for s in SOURCES for i in range(N[s])], chunksize=1)
    json.dump(R, open(t3.OUT / "t3_bias_fit.json", "w"))
    T = t3.QMC_TRUE; print("truth of the QMC reference:", T)
    for s in SOURCES:
        Q = [r["fits"] for r in R if r["source"] == s]
        if not Q: continue
        b = np.array([[q[0]["theta"], q[0]["eps"], q[0]["w0w1"], q[0]["cost"], q[0]["e"][0], q[0]["e"][1], q[0]["e"][3]] for q in Q]); u, n = np.unique(b[:, :3], axis=0, return_counts=True)
        print(f"{s}: {len(Q)} maps | answers (theta, eps, w0/w1: count) " + "; ".join("%.2f/%g/%.1f: %d" % (*x, k) for x, k in zip(u, n)))
        print("   mean answer minus truth: theta %+.3f deg, eps %+.2f, w0/w1 %+.3f | residual median %.4f (range %.4f-%.4f) | fitted c weight %.2f, temperature %.1f K, extra blur %.1f meV" % (
            b[:, 0].mean() - T["theta"], b[:, 1].mean() - T["eps"], b[:, 2].mean() - T["w0w1"], np.median(b[:, 3]), b[:, 3].min(), b[:, 3].max(), *np.median(b[:, 4:], 0)))
