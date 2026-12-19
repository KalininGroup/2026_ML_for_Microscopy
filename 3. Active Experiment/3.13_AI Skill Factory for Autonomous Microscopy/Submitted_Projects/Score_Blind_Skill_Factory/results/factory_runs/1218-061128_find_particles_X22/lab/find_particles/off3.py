"""off3: replay captured tiles through try0 and try1 _analyse and compare F1 (offline, no twin)."""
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
m1 = load(BASE + "loop1/find_particles/try1/skill.py", "s1")


def f1_of(pos, cap):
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
for s in (357, 481, 482, 189, 132, 148):
    pth = OUT + "cap_%d.pkl" % s
    if os.path.exists(pth):
        caps[s] = pickle.load(open(pth, "rb"))
print("captures:", sorted(caps))


def run(mod, c, debug=False):
    a = c["args"]
    return mod._analyse(a["tiles"], dict(a["geo"], eqs=[0] * a["nl"]), a["px"], a["n"], a["x0"], a["y0"], a["size_nm"], a["aspect"], a["cov"], debug)


base = {}
for s, c in caps.items():
    r = run(m0, c)
    base[s] = f1_of(r["positions_nm"], c)
    print("try0 seed %d %s: F1 %.3f tp %d found %d true %d" % ((s, c["params"]["size_nm"], ) + base[s]))

configs = [(30.0, 0.4), (20.0, 0.4), (40.0, 0.4), (50.0, 0.4), (30.0, 0.3), (30.0, 0.5), (35.0, 0.4)]
if len(sys.argv) > 1:
    configs = [(float(sys.argv[1]), float(sys.argv[2]))]
for pct, cmin in configs:
    m1.TILT_REF_PERCENTILE = pct
    m1.TILT_COS_MIN = cmin
    out = []
    for s, c in caps.items():
        r = run(m1, c)
        f = f1_of(r["positions_nm"], c)
        out.append("%d:%.3f(%+.3f,tp%d/%d/%d,n%d,cos%.2f)" % (s, f[0], f[0] - base[s][0], f[1], f[2], f[3], r["tilt_measured_bodies"], r["tilt_cos_median"] or -1))
    print("pct %.0f cosmin %.1f: %s" % (pct, cmin, " ".join(out)))
