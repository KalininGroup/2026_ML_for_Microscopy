import numpy as np, json, collections
from v3lib import *
import controller as C
U = dev_units(); IDX = C.index(U)
U20 = [u for u in U if u["voltage"] == 20000]          # unique 20 kV units: start-at-20 evaluated once each
def start20_rows(width_mult=2.0, lo=0.10, hi=0.70, dwell=False):
    C.LO, C.HI = lo, hi
    old = C.TOL
    rows = []
    for tr, te in folds_double(U):
        E, m = fit_estimators(tr)
        for u in te:
            if u["voltage"] != 20000: continue
            C.TOL = old * width_mult / 2.0
            r = C.control(u, E, m, IDX, start20=True, allow_dwell=dwell)
            C.TOL = old
            rows.append(dict(err=abs(r["est"]-u["ref"])*100, accepted=r["accepted"], specimen=u["specimen"], cost=r["cost"]))
    C.LO, C.HI = 0.10, 0.70
    return rows
base = start20_rows()
print("== START at 20 kV, cheap image + acceptance test, UNIQUE 20 kV units (n=34), doubly held-out")
print(fmt(outcomes(base), "declared constants (width<=10 pp, 10-70%)"))
allacc = [dict(r, accepted=True) for r in base]; print(fmt(outcomes(allacc), "accept all (no test)"))
# random abstention at the same coverage
k = sum(r["accepted"] for r in base); rng = np.random.default_rng(0); wr = []
for _ in range(5000):
    pick = rng.choice(len(base), k, replace=False); wr.append(np.mean([base[i]["err"] > 5 for i in pick]))
obs = outcomes(base)["wrong_rate"]
print(f"random abstention at same coverage ({k}/{len(base)}): wrong-rate median {np.median(wr)*100:.1f}% [5-95%: {np.percentile(wr,5)*100:.1f}-{np.percentile(wr,95)*100:.1f}]; "
      f"P(random <= observed {obs*100:.1f}%) = {np.mean(np.array(wr) <= obs):.4f}")
print("\nsensitivity to the declared constants (not used for selection):")
for wm in (1.5, 2.0, 3.0):
    for lo, hi in ((0.05, 0.80), (0.10, 0.70), (0.15, 0.60)):
        print(fmt(outcomes(start20_rows(wm, lo, hi)), f"  width<={wm*5:.1f} pp, range {lo*100:.0f}-{hi*100:.0f}%"))
# risk-coverage with bracket width as the confidence score, cheap image at each voltage, doubly held-out
print("\nAURC of bracket width as a confidence score (lower is better), cheap image, doubly held-out:")
for v in (10000, 20000):
    err, sc = [], []
    for tr, te in folds_double(U):
        E, m = fit_estimators(tr)
        for u in te:
            if u["voltage"] != v: continue
            err.append(abs(E["low_E1v"](u) - u["ref"]) * 100); sc.append(width(u, "low", m["sigma_low"]))
    err = np.array(err); o = np.argsort(sc); a = np.mean(np.cumsum(err[o]) / np.arange(1, len(err)+1))
    orc = np.mean(np.cumsum(np.sort(err)) / np.arange(1, len(err)+1))
    rnd = [np.mean(np.cumsum(err[p]) / np.arange(1, len(err)+1)) for p in (rng.permutation(len(err)) for _ in range(5000))]
    print(f"  {v//1000} kV: bracket {a:.2f} | random median {np.median(rnd):.2f} [5-95%: {np.percentile(rnd,5):.2f}-{np.percentile(rnd,95):.2f}] | oracle {orc:.2f} | P(random<=bracket) {np.mean(np.array(rnd)<=a):.4f}")
