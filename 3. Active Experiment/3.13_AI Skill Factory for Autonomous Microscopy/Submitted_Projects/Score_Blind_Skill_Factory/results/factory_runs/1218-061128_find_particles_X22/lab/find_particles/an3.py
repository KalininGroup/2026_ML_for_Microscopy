"""an3: replay try0 and try2 _analyse on one saved capture; print F1 of both."""
import importlib.util
import math
import pickle
import sys

BASE = "<repo>/results/factory_runs/1218-061128_find_particles_X22/"
OUT = BASE + "lab/find_particles/"
seed = int(sys.argv[1])
which = sys.argv[2:] or ["try0", "try2"]
c = pickle.load(open(OUT + "cap_%d.pkl" % seed, "rb"))
a = c["args"]
ox, oy = c["offset"]
T = c["truth"]
P = c["params"]


def f1_of(pos):
    ps = [p for p in T if P["size_nm"][0] <= p["D"] <= P["size_nm"][1] and P["aspect"][0] <= p["A"] <= P["aspect"][1]]
    used, tp = set(), 0
    for x, y in pos:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p["x"] - (x + ox), p["y"] - (y + oy)) <= 0.5 * p["D"] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(pos) if pos else 0.0
    rec = tp / len(ps) if ps else 1.0
    return (2 * prec * rec / (prec + rec) if prec + rec else 0.0), tp, len(pos), len(ps)


for w in which:
    spec = importlib.util.spec_from_file_location("s_" + w, BASE + "loop1/find_particles/%s/skill.py" % w)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    r = m._analyse(a["tiles"], dict(a["geo"], eqs=[0] * a["nl"]), a["px"], a["n"], a["x0"], a["y0"], a["size_nm"], a["aspect"], a["cov"], False)
    f = f1_of(r["positions_nm"])
    print("seed %d %s %s %s: F1 %.3f tp %d found %d true %d copies %s" % ((seed, P["size_nm"], P["aspect"], w) + f + (r.get("bodies_with_several_copies"),)))
    sys.stdout.flush()
