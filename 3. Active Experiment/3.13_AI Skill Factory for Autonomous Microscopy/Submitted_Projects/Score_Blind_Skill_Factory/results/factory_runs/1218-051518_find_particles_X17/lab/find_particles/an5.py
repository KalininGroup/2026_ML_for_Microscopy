import pickle, math
import numpy as np
LAB = "results/factory_runs/1218-051518_find_particles_X17/lab/find_particles/"
out = pickle.load(open(LAB + "exp1_430_440_226_407.pkl", "rb"))
PX = 2.936; FS = math.sqrt(3) / 2


def f1_of(o, pos):
    P = o["params"]; lo, hi = P["size_nm"]; a_lo, a_hi = P["aspect"]
    ps = [p for p in o["particles"] if lo <= p["D"] <= hi and a_lo <= p["a"] <= a_hi]
    ox, oy = o["ox"], o["oy"]
    used = set(); tp = 0
    for (x, y) in pos:
        x += ox; y += oy
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x"] - x, p["y"] - y) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1; break
    n = len(pos); t = len(ps)
    pr = tp / n if n else 0; rc = tp / t if t else 1
    return (2 * pr * rc / (pr + rc) if pr + rc else 0), tp, n, t


def otsu(v):
    s = np.sort(v); n = len(s)
    best = (-1, None, None)
    cs = np.cumsum(s); tot = cs[-1]
    for k in range(int(0.1 * n), int(0.9 * n)):
        n0, n1 = k + 1, n - k - 1
        if n1 < 1: break
        m0 = cs[k] / n0; m1 = (tot - cs[k]) / n1
        bv = n0 * n1 * (m0 - m1) ** 2
        if bv > best[0]:
            best = (bv, 0.5 * (s[k] + s[k + 1]), (m0, m1, np.std(s[:k + 1]), np.std(s[k + 1:]), n0 / n))
    return best


for seed in (430, 440, 226, 407):
    o = out[seed]; P = o["params"]; lo, hi = P["size_nm"]; a_lo, a_hi = P["aspect"]
    det = o["det"]
    x, y, eqd, a, de, area, l, w, fill, depth = det.T
    elong = (a >= 1.8) & (fill >= 0.55) & (w / PX >= 2.0)
    D = np.where(elong, (1.5 * w ** 2 * (l / FS)) ** (1 / 3), eqd)
    A = np.where(elong, l / FS / w, a)
    inbox = (np.abs(x - o["truth"]["centre_nm"][0]) <= 3000) & (np.abs(y - o["truth"]["centre_nm"][1]) <= 3000)
    win = inbox & (lo <= D) & (D <= hi) & (A >= a_lo / 1.2) & (A <= a_hi * 1.2)
    f0 = f1_of(o, list(zip(x[win], y[win])))
    pool = win & elong
    d_ = depth[pool]
    bv, thr, info = otsu(d_)
    m0, m1, s0, s1, frac0 = info
    sep = abs(m0 - m1) / math.sqrt(0.5 * (s0 ** 2 + s1 ** 2))
    print(seed, P, "pool", pool.sum(), "otsu thr %.2f  means %.2f / %.2f  sd %.2f / %.2f  frac_deep %.2f  sep %.2f" % (thr, m0, m1, s0, s1, frac0, sep))
    print("   base F1 %.3f tp %d found %d true %d" % f0)
    for name, th in (("otsu", thr), ("-7", -7.0), ("-8", -8.0), ("0.7*med", 0.7 * np.median(d_)), ("0.8*med", 0.8 * np.median(d_))):
        keep = win & (~elong | (depth <= th))
        print("   %-8s thr %.2f  F1 %.3f tp %d found %d true %d" % ((name, th) + f1_of(o, list(zip(x[keep], y[keep])))))
