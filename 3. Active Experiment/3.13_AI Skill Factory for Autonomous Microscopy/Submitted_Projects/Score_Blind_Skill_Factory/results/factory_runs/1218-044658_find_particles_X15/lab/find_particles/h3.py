"""offline: F1 of decision rules on re-analysed detections of 278 / 482"""
import sys, math, pickle
import numpy as np
sys.path.insert(0, "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles")
import h1
path = sys.argv[1]
o = h1.run(path)
data = {}
for seed, (sc, dt, res) in o.items():
    pk = pickle.load(open(h1.LAB + "exp1_%d.pkl" % seed, "rb"))
    data[seed] = (pk, np.array(res["detections"]), res["pixel_nm"])


def evaluate(rule, verbose=False):
    out = []
    for seed, (pk, det, pxn) in data.items():
        lo, hi = pk["params"]["size_nm"]; alo, ahi = pk["params"]["aspect"]
        x, y, eqd, a, de, area, l, w, fill, dep, dmean, dmed = det.T
        sel = rule(dict(lo=lo, hi=hi, alo=alo, ahi=ahi, pxn=pxn, eqd=eqd, a=a, area=area, l=l, w=w, fill=fill, dep=dep, dmean=dmean, dmed=dmed))
        pos = list(zip(x[sel], y[sel]))
        out.append(h1.score(pk, pos))
    f1 = np.mean([o_[3] for o_ in out])
    return out, round(float(f1), 3)


def base(c):
    return (c["lo"] <= c["eqd"]) & (c["eqd"] <= c["hi"]) & (c["a"] >= c["alo"] / 1.2) & (c["a"] <= c["ahi"] * 1.2)


def make(T_FLAT=0.92, amin=1.4, fillmin=0.55, dtol_lo=1.0, dtol_hi=1.0, mode="thr", stat="dep", asp_corr=False, ref_asp=3.5):
    def rule(c):
        dp = np.abs(c[stat])
        eqd, a, w, l, fill, area = c["eqd"], c["a"], c["w"], c["l"], c["fill"], c["area"]
        # flat references
        ref = (a >= ref_asp) & (fill >= 0.6) & (w >= 3 * c["pxn"]) & (eqd >= 0.6 * c["lo"])
        kref = np.median(dp[ref] / w[ref])
        cm = np.median(eqd[ref] / (area[ref] * dp[ref]) ** (1 / 3))
        Dm = cm * (area * dp) ** (1 / 3)
        t = np.clip(kref * w / np.maximum(dp, 1e-9), 0.15, 1.0)
        elong = (a >= amin) & (fill >= fillmin) & (w >= 3 * c["pxn"])
        if mode == "thr":
            De = np.where(t >= T_FLAT, eqd, Dm)
        elif mode == "max":
            De = np.maximum(eqd, Dm)
        else:
            De = eqd
        # aspect: apparent for flat, corrected for tilted
        cb = np.sqrt(1 - t * t)
        Lc = (l - w * cb) / t
        ae = np.where(t >= T_FLAT, a, np.maximum(a, Lc / w)) if asp_corr else a
        okD = (c["lo"] / dtol_lo <= De) & (De <= c["hi"] * dtol_hi)
        okA = (ae >= c["alo"] / 1.2) & (ae <= c["ahi"] * 1.2)
        return elong & okD & okA
    return rule


print("base", evaluate(base))
for stat in ("dep", "dmean"):
    for mode in ("thr", "max"):
        for T in (0.85, 0.92, 1.01):
            if mode == "max" and T != 0.92:
                continue
            print(stat, mode, T, evaluate(make(T_FLAT=T, mode=mode, stat=stat)))
print("amin variants (dep, thr .92)")
for amin in (1.2, 1.4, 1.8, 2.2):
    print(" amin", amin, evaluate(make(amin=amin)))
print("fill variants")
for fm in (0.4, 0.5, 0.6, 0.65):
    print(" fill", fm, evaluate(make(fillmin=fm)))
print("window variants")
for dl, dh in ((1.05, 1.0), (1.1, 1.0), (1.0, 1.1), (1.1, 1.1), (0.95, 1.0)):
    print(" dtol", dl, dh, evaluate(make(dtol_lo=dl, dtol_hi=dh)))
print("aspect corrected", evaluate(make(asp_corr=True)))
