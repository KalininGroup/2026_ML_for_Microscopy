"""an1: offline replay of try0 _analyse on saved captures; compare measured (D, aspect) with ground truth per detection."""
import importlib.util
import math
import os
import pickle
import sys

import numpy as np

BASE = "<repo>/results/factory_runs/1218-061128_find_particles_X22/"
OUT = BASE + "lab/find_particles/"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


m0 = load(BASE + "loop1/find_particles/try0/skill.py", "s0")
caps = {}
for s in (357, 481, 482, 148, 189, 132):
    pth = OUT + "cap_%d.pkl" % s
    if os.path.exists(pth):
        caps[s] = pickle.load(open(pth, "rb"))
c = caps[357]
print(c.keys(), c["params"], c["offset"], len(c["truth"]), c["truth"][0])
for s, c in caps.items():
    a = c["args"]
    r = m0._analyse(a["tiles"], dict(a["geo"], eqs=[0] * a["nl"]), a["px"], a["n"], a["x0"], a["y0"], a["size_nm"], a["aspect"], a["cov"], True)
    ox, oy = c["offset"]
    T = c["truth"]
    tx = np.array([p["x"] for p in T]); ty = np.array([p["y"] for p in T]); tD = np.array([p["D"] for p in T]); tA = np.array([p["A"] for p in T])
    det = np.array(r["detections"])   # x, y, eqd, a, de, area, l, w, fill, depth
    print("seed", s, c["params"], "n det", len(det), "n truth", len(T), "px", a["px"] * 1e9)
    rows = []
    for d in det:
        dist = np.hypot(tx - (d[0] + ox), ty - (d[1] + oy))
        j = int(np.argmin(dist))
        if dist[j] <= 0.5 * tD[j] + 5:
            rows.append((d[2], d[3], tD[j], tA[j], d[6], d[7], j))
    rows = np.array(rows)
    print(" matched-any detections:", len(rows))
    if len(rows):
        rod = rows[:, 3] >= 2.5
        rr = rows[rod]
        if len(rr):
            print(" rods matched:", len(rr), "median measD/trueD %.3f" % np.median(rr[:, 0] / rr[:, 2]), "p10 %.3f p90 %.3f" % tuple(np.percentile(rr[:, 0] / rr[:, 2], [10, 90])),
                  "| measA/trueA median %.3f p10 %.3f p90 %.3f" % ((np.median(rr[:, 1] / rr[:, 3]),) + tuple(np.percentile(rr[:, 1] / rr[:, 3], [10, 90]))))
            # true length / width of the rods if D, A give them: D^3 = 1.5 w^2 L, L = A w -> w = (D^3/(1.5 A))^(1/3)
            wt = (rr[:, 2] ** 3 / (1.5 * rr[:, 3])) ** (1 / 3.0)
            Lt = rr[:, 3] * wt
            print("   w_meas/w_true median %.3f p10 %.3f p90 %.3f" % ((np.median(rr[:, 5] / wt),) + tuple(np.percentile(rr[:, 5] / wt, [10, 90]))),
                  "| l_meas/L_true median %.3f p10 %.3f p90 %.3f" % ((np.median(rr[:, 4] / Lt),) + tuple(np.percentile(rr[:, 4] / Lt, [10, 90]))))
    pickle.dump(r, open(OUT + "r0_%d.pkl" % s, "wb"))
