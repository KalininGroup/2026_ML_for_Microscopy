"""offline grid: calibration percentile for the mass diameter, mixing rule, lower-edge tolerance"""
import sys, math, pickle, itertools
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles")
import h1
path = sys.argv[1]
o = h1.run(path)
data = {}
for seed, (sc, dt, res) in o.items():
    pk = pickle.load(open(h1.LAB + "exp1_%d.pkl" % seed, "rb"))
    data[seed] = (pk, np.array(res["detections"]), res["pixel_nm"])


def evaluate(rule):
    out = []
    for seed, (pk, det, pxn) in data.items():
        lo, hi = pk["params"]["size_nm"]; alo, ahi = pk["params"]["aspect"]
        x, y, eqd, a, de, area, l, w, fill, dep, dmean, dmed = det.T
        sel = rule(dict(lo=lo, hi=hi, alo=alo, ahi=ahi, pxn=pxn, eqd=eqd, a=a, area=area, l=l, w=w, fill=fill, dep=dep))
        out.append(h1.score(pk, list(zip(x[sel], y[sel]))))
    return [o_[:3] for o_ in out], round(float(np.mean([o_[3] for o_ in out])), 3), [o_[3] for o_ in out]


def make(q=70, mix="mass", T=0.9, lo_tol=1.0, hi_tol=1.0, refwin=True, a_min_ref=3.5, amin=1.4):
    def rule(c):
        dp = np.abs(c["dep"]); eqd, a, w, l, fill, area = c["eqd"], c["a"], c["w"], c["l"], c["fill"], c["area"]
        pxn = c["pxn"]
        ref = (a >= a_min_ref) & (fill >= 0.6) & (w >= 3 * pxn)
        if refwin:
            ref &= (eqd >= c["lo"] * 0.8) & (eqd <= c["hi"] * 1.2)
        else:
            ref &= (eqd >= 0.6 * c["lo"])
        mass3 = (area * dp) ** (1 / 3)
        ratio = eqd / mass3
        cm = np.percentile(ratio[ref], q)
        Dm = cm * mass3
        kq = np.percentile(dp[ref] / w[ref], 100 - q) if q > 50 else np.median(dp[ref] / w[ref])
        t = np.clip(kq * w / np.maximum(dp, 1e-9), 0.15, 1.0)
        elong = (a >= amin) & (fill >= 0.55) & (w >= 3 * pxn)
        if mix == "mass":
            De = Dm
        elif mix == "thr":
            De = np.where(t >= T, eqd, Dm)
        elif mix == "max":
            De = np.maximum(eqd, Dm)
        elif mix == "avg":
            De = np.sqrt(eqd * Dm)
        else:
            De = eqd
        ok = elong & (De >= c["lo"] / lo_tol) & (De <= c["hi"] * hi_tol) & (a >= c["alo"] / 1.2) & (a <= c["ahi"] * 1.2)
        return ok
    return rule


print("geom only", evaluate(make(mix="geom")))
for refwin in (True, False):
    for q in (50, 70, 85):
        for mix in ("mass", "thr", "max", "avg"):
            for lt in (1.0, 1.05):
                print("refwin", refwin, "q", q, mix, "lo_tol", lt, evaluate(make(q=q, mix=mix, lo_tol=lt, refwin=refwin)))
