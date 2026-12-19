"""Offline harness: run a skill module's _analyse on saved tiles and score with the grader's rule."""
import sys, math, importlib.util, time
import numpy as np

LAB = "<repo>/results/factory_runs/1218-044718_find_particles_X16/lab/find_particles"


def load_mod(path):
    spec = importlib.util.spec_from_file_location("m_" + str(abs(hash(path))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score(pos, P, off, lo, hi, a0, a1):
    ps = [p for p in P if lo <= p[2] <= hi and a0 <= p[3] <= a1]
    found = [(float(v[0]) + off[0], float(v[1]) + off[1]) for v in pos]
    used, tp = set(), 0
    for x, y in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p[0] - x, p[1] - y) <= 0.5 * p[2] + 5:
                used.add(i); tp += 1
                break
    prec = tp / len(found) if found else 0.0
    rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return len(ps), len(found), tp, f1


def run_seed(mod, seed):
    z = np.load("%s/seed%d.npz" % (LAB, seed))
    X, ij = z["X"], z["ij"]
    tiles = [dict(ij=(int(a), int(b)), x=X[k].astype(np.float64)) for k, (a, b) in enumerate(ij)]
    lo, hi, a0, a1 = float(z["lo"]), float(z["hi"]), float(z["a0"]), float(z["a1"])
    x0, y0 = z["x0y0"]
    res = mod._analyse(tiles, float(z["px"]), int(z["n"]), float(x0), float(y0), (lo, hi), (a0, a1), True)
    sc = score(res["positions_nm"], z["P"], z["off"], lo, hi, a0, a1)
    return res, sc, z


if __name__ == "__main__":
    mod = load_mod(sys.argv[1])
    for s in sys.argv[2:]:
        t = time.time()
        res, sc, z = run_seed(mod, int(s))
        print(s, "q", (float(z["lo"]), float(z["hi"]), float(z["a0"]), float(z["a1"])), "true/found/matched/f1 %d %d %d %.3f" % sc, "%.1fs" % (time.time() - t), flush=True)
