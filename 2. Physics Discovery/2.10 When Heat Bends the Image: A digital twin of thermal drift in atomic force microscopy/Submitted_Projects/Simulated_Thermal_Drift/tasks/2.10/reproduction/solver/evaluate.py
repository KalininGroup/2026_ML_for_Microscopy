import numpy as np, csv
from twin import *
from worlds import *
from estimators import *
TP, XP, YP = raster(64, SCAN_S)          # 64 x 64 pixels are enough for error statistics
REF = surface(XP, YP)


def arms_for(cal, c, full=True):
    m = {"instant V3": Linear(f_instant, cal["V3"], c), "old two-lag P1": old_two_lag(cal["P1"], c),
         "two-lag V3": old_two_lag(cal["V3"], c),
         "bank V3": Linear(f_bank, cal["V3"], c), "bank P3": Linear(f_bank, cal["P3"], c), "bank P1": Linear(f_bank, cal["P1"], c),
         "kalman refit V3": Linear(f_kalman, cal["V3"], c), "kalman refit P3": Linear(f_kalman, cal["P3"], c)}
    nom = Linear.__new__(Linear); nom.feat, nom.c, nom.w = f_kalman, c, nominal_map()
    m["kalman nominal"] = nom
    return m


def run_world(seed, wid, c, fuse_with=("bank V3", "kalman refit V3"), phases=("hold early", "hold late", "heating", "cooling")):
    rng = np.random.default_rng([seed, wid])
    p, extra = make_world(rng)
    cal = calibration(p, rng)
    q = remount(p, rng)
    models = arms_for(cal, c)
    rows = []
    for j, T in enumerate(tests(q, rng)):
        pred = {k: m.predict(T["sensors"]) for k, m in models.items()}
        for ph in phases:
            t0 = T["prog"].starts[ph]; tq = t0 + TP.ravel()
            rel = lambda y: interp(T["t"], y, tq) - interp(T["t"], y, np.array([t0]))
            d = rel(T["truth"]); tr, zr = T["revisits"][ph]
            est = {"none": 0 * d, **{k: rel(v) for k, v in pred.items()},
                   "rate before": rate_before(tr, zr, tq), "rate ends": rate_ends(tr, zr, tq),
                   "revisits live": interp_live(tr, zr, tq), "revisits after": interp_after(tr, zr, tq)}
            for k in fuse_with:
                for cz in (True, False):
                    est[f"fused {k} {'live' if cz else 'after'}"] = fuse(models[k], T["sensors"], tr[1:], zr[1:], tq, cz)
                est[f"tracked before + {k}"] = fuse(models[k], T["sensors"], *T["before"][ph], tq, False, t0=t0)
            for a, e in est.items():
                r = d - e
                img = surface(XP - r[:, 0].reshape(XP.shape), YP - r[:, 1].reshape(XP.shape)) + r[:, 2].reshape(XP.shape) - REF
                x = np.sqrt(np.mean(r ** 2, 0))
                rows.append(dict(world=wid, extra=int(extra), prog=j, mode=T["mode"], twostep=int("two" in T["prog"].name), phase=ph, arm=a,
                                 X=x[0], Y=x[1], Z=x[2], D3=np.sqrt(np.sum(x ** 2)), scan=np.sqrt(np.mean(img ** 2))))
    return rows


def table(rows, mode, phase, key="D3"):
    arms = list(dict.fromkeys(r["arm"] for r in rows)); out = {}
    for a in arms:
        w = {}
        for r in rows:
            if r["arm"] == a and r["mode"] == mode and r["phase"] == phase: w.setdefault(r["world"], []).append(r[key])
        out[a] = np.array([np.mean(w[k]) for k in sorted(w)])
    return out
