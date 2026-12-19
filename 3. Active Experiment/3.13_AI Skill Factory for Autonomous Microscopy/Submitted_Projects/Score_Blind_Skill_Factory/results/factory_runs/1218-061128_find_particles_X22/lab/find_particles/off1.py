"""off1: offline estimator study on the captured tiles (no twin)."""
import importlib.util
import math
import pickle
import sys

import numpy as np

BASE = "<repo>/results/factory_runs/1218-061128_find_particles_X22/"
SK = BASE + sys.argv[1] if len(sys.argv) > 1 else BASE + "loop1/find_particles/try0/skill.py"
OUT = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_x", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

FS0 = math.sqrt(3) / 2


def f1_of(pos, cap, off):
    ox, oy = cap["offset"]
    ps = [p for p in cap["truth"] if cap["params"]["size_nm"][0] <= p["D"] <= cap["params"]["size_nm"][1]
          and cap["params"]["aspect"][0] <= p["A"] <= cap["params"]["aspect"][1]]
    used, tp = set(), 0
    for x, y in pos:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x"] - (x + ox), p["y"] - (y + oy)) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(pos) if pos else 0.0
    rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, tp, len(pos), len(ps)


caps = {}
for s in (357, 481, 482):
    caps[s] = pickle.load(open(OUT + "cap_%d.pkl" % s, "rb"))

allrows = []
dets = {}
for s, c in caps.items():
    a = c["args"]
    res = mod._analyse(a["tiles"], dict(a["geo"], eqs=[0] * a["nl"]), a["px"], a["n"], a["x0"], a["y0"], a["size_nm"], a["aspect"], a["cov"], True)
    det = np.array(res["detections"])        # x, y, eqd, a, de, area, l, w, fill, depth
    dets[s] = det
    ox, oy = c["offset"]
    T = c["truth"]
    print(s, "baseline", f1_of(res["positions_nm"], c, None))
    for p in T:
        if p["A"] >= 3 and 25 <= p["D"] <= 80:
            dd = np.hypot(det[:, 0] + ox - p["x"], det[:, 1] + oy - p["y"])
            j = int(np.argmin(dd))
            if dd[j] <= 0.5 * p["D"] + 5 and det[j][8] >= 0.55 and det[j][6] / det[j][7] >= 1.8:
                d = p["size"]["d"]; L = p["size"]["L"]
                allrows.append((s, p["D"], d, L, det[j][7], det[j][6], det[j][2], det[j][3], det[j][8]))
R = np.array(allrows)
print("n matched elongated rods", len(R))
trueD, d, L, w, l, D0 = R[:, 1], R[:, 2], R[:, 3], R[:, 4], R[:, 5], R[:, 6]
print("w - d: mean %.2f sd %.2f   (nm)" % ((w - d).mean(), (w - d).std()))
print("l / L: median %.3f  mean %.3f  10%% %.3f 90%% %.3f" % (np.median(l / L), (l / L).mean(), np.percentile(l / L, 10), np.percentile(l / L, 90)))
print("D0/trueD median %.3f sd %.3f" % (np.median(D0 / trueD), np.std(D0 / trueD)))
D1 = (1.5 * w * w * l) ** (1 / 3)
print("no foreshortening: D1/trueD median %.3f sd %.3f" % (np.median(D1 / trueD), np.std(D1 / trueD)))
sel = (trueD > 36) & (trueD < 60)
for name, DD in (("fs0.866", D0), ("fs1", D1)):
    r = DD[sel] / trueD[sel]
    print(name, "in 36-60: n %d median %.3f mean %.3f sd %.3f 10%% %.3f 90%% %.3f" % (sel.sum(), np.median(r), r.mean(), r.std(), np.percentile(r, 10), np.percentile(r, 90)))
# w error vs d
for lo_, hi_ in ((9, 14), (14, 20), (20, 26), (26, 40)):
    q = (d >= lo_) & (d < hi_)
    if q.sum():
        print("d in %d-%d: n %d  w-d mean %.2f sd %.2f   l/L median %.2f" % (lo_, hi_, q.sum(), (w - d)[q].mean(), (w - d)[q].std(), np.median((l / L)[q])))

# sweep: window edges and foreshortening on the full pipeline
lo, hi = 40.0, 120.0
print("sweep (mean F1 over 3 seeds): FS, lo_eff -> F1 per seed")
for fs in (0.866, 0.93, 1.0):
    for lo_eff in (36, 38, 40, 42, 44):
        f = []
        for s, c in caps.items():
            det = dets[s]
            pos = []
            for r in det:
                x, y, eqd, a, de, area, l, w_, fill, depth = r
                if l > max(300.0, 3 * hi):
                    continue
                if not (a >= 1.8 and fill >= 0.55 and w_ / 2.936 >= 2.0):
                    continue
                lc = l / fs
                D = (1.5 * w_ * w_ * lc) ** (1 / 3)
                A = lc / w_
                if D < lo_eff or D > hi:
                    continue
                if not (A >= 3.0 / 1.2 and A <= 50 * 1.2):
                    continue
                if abs(x - c["args"]["x0"] * 1e9) > 3000 or abs(y - c["args"]["y0"] * 1e9) > 3000:
                    continue
                pos.append([x, y])
            f.append(f1_of(pos, c, None)[0])
        print("  fs %.3f lo_eff %d: %s mean %.3f" % (fs, lo_eff, " ".join("%.3f" % v for v in f), np.mean(f)))
