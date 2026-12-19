"""off2: does the dark depth of a rod predict its tilt (l / L)?"""
import importlib.util
import math
import pickle

import numpy as np

BASE = "<repo>/results/factory_runs/1218-061128_find_particles_X22/"
OUT = BASE + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_x", BASE + "loop1/find_particles/try0/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
rows = []
for s in (357, 481, 482):
    c = pickle.load(open(OUT + "cap_%d.pkl" % s, "rb"))
    a = c["args"]
    res = mod._analyse(a["tiles"], dict(a["geo"], eqs=[0] * a["nl"]), a["px"], a["n"], a["x0"], a["y0"], a["size_nm"], a["aspect"], a["cov"], True)
    det = np.array(res["detections"])
    ox, oy = c["offset"]
    for p in c["truth"]:
        if p["A"] >= 3 and 25 <= p["D"] <= 80 and p["shape"] == "rod":
            dd = np.hypot(det[:, 0] + ox - p["x"], det[:, 1] + oy - p["y"])
            j = int(np.argmin(dd))
            if dd[j] <= 0.5 * p["D"] + 5 and det[j][8] >= 0.55 and det[j][6] / det[j][7] >= 1.8 and det[j][4] > 40:
                rows.append((s, p["size"]["d"], p["size"]["L"], det[j][7], det[j][6], -det[j][9], det[j][5], p["D"]))
R = np.array(rows)
d, L, w, l, q, area, D = R[:, 1], R[:, 2], R[:, 3], R[:, 4], R[:, 5], R[:, 6], R[:, 7]
print("n", len(R), "materials/shape rods only")
ratio = l / L
print("corr(log q, log ratio) = %.3f" % np.corrcoef(np.log(q), np.log(ratio))[0, 1])
print("corr(log q/w, log ratio) = %.3f" % np.corrcoef(np.log(q / w), np.log(ratio))[0, 1])
# depth vs width: how does q scale with w for well-aligned rods?
good = ratio > 0.9
A = np.vstack([np.ones(good.sum()), np.log(w[good])]).T
cf, *_ = np.linalg.lstsq(A, np.log(q[good]), rcond=None)
print("flat rods (l/L>0.9, n=%d): log q = %.2f + %.2f log w" % (good.sum(), cf[0], cf[1]))
pred = np.exp(cf[0] + cf[1] * np.log(w))
rel = q / pred                       # >1 expected for tilted rods (longer path)
print("corr(log rel, log ratio) = %.3f" % np.corrcoef(np.log(rel), np.log(ratio))[0, 1])
for lo_, hi_ in ((0.0, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.0), (1.0, 2.0)):
    k = (ratio >= lo_) & (ratio < hi_)
    if k.sum():
        print("l/L in %.1f-%.1f: n %3d  rel depth median %.2f  (10-90%%: %.2f-%.2f)" % (lo_, hi_, k.sum(), np.median(rel[k]), np.percentile(rel[k], 10), np.percentile(rel[k], 90)))
# scatter of rel for flat rods = noise floor of the depth estimate
print("rel depth scatter flat rods sd of log: %.3f; all rods: %.3f" % (np.log(rel[good]).std(), np.log(rel).std()))
# fill ratio vs l/L?
print("corr(fill, ratio) =", np.corrcoef(R[:, 6] * 0 + 1, ratio)[0, 1] if False else "n/a")
