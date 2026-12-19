import pickle, math, sys
import numpy as np
LAB = "results/factory_runs/1218-051518_find_particles_X17/lab/find_particles/"
out = pickle.load(open(LAB + "exp1_430_440_226_407.pkl", "rb"))
PX = 2.936
FS = math.sqrt(3) / 2


def f1_of(o, pos):
    P = o["params"]; lo, hi = P["size_nm"]; a_lo, a_hi = P["aspect"]
    ps = o["particles"]; ox, oy = o["ox"], o["oy"]
    ps = [p for p in ps if lo <= p["D"] <= hi and a_lo <= p["a"] <= a_hi]
    used = set(); tp = 0
    for (x, y) in pos:
        x += ox; y += oy
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1; break
    n = len(pos); t = len(ps)
    pr = tp / n if n else 0; rc = tp / t if t else 1
    return (2 * pr * rc / (pr + rc) if pr + rc else 0), tp, n, t


def run(o, mode, pct=90, dtol=1.0, a_scat=1.2, wmode="rect"):
    P = o["params"]; lo, hi = P["size_nm"]; a_lo, a_hi = P["aspect"]
    det = o["det"]
    # cols: 0 x,1 y,2 eqd,3 a,4 de,5 area,6 l,7 w,8 fill,9 depth
    x, y, eqd, a, de, area, l, w, fill, depth = det.T
    elong = (a >= 1.8) & (fill >= 0.55) & (w / PX >= 2.0)
    if wmode == "area":
        w2 = np.where(elong, area / np.maximum(l, 1e-6), w)
    else:
        w2 = w
    Apop = None
    if mode in ("pop",):
        sel = elong & (w2 / PX >= 4.0) & (l / np.maximum(w2, 1e-6) >= 2.0)
        if sel.sum() >= 20:
            Apop = float(np.percentile(l[sel] / w2[sel], pct) / 1.0)
    D = np.empty(len(det)); A = np.empty(len(det))
    for i in range(len(det)):
        if elong[i]:
            if mode == "pop" and Apop is not None:
                Li = max(l[i], Apop * w2[i])
            else:
                Li = l[i] / FS
            D[i] = (1.5 * w2[i] ** 2 * Li) ** (1 / 3)
            A[i] = Li / w2[i]
        else:
            D[i] = eqd[i]; A[i] = a[i]
    pos = []
    for i in range(len(det)):
        if abs(x[i] - o["truth"]["centre_nm"][0]) > 3000 or abs(y[i] - o["truth"]["centre_nm"][1]) > 3000:
            continue
        if lo / dtol <= D[i] <= hi * dtol and a_lo / a_scat <= A[i] <= a_hi * a_scat:
            pos.append((x[i], y[i]))
    return f1_of(o, pos), Apop


for seed in (430, 440, 226, 407):
    o = out[seed]
    print(seed, o["params"])
    for name, kw in (("v0 current", dict(mode="cur")), ("area-width", dict(mode="cur", wmode="area")),
                     ("pop90", dict(mode="pop")), ("pop90 area", dict(mode="pop", wmode="area")),
                     ("pop80 area", dict(mode="pop", wmode="area", pct=80)), ("pop95 area", dict(mode="pop", wmode="area", pct=95)),
                     ("pop90 area dtol1.1", dict(mode="pop", wmode="area", dtol=1.1)),
                     ("pop90 area dtol1.1", dict(mode="pop", wmode="area", dtol=1.1))):
        (f, tp, n, t), Ap = run(o, **kw)
        print("   %-22s F1 %.3f tp %d found %d true %d  Apop %s" % (name, f, tp, n, t, None if Ap is None else round(Ap, 2)))
