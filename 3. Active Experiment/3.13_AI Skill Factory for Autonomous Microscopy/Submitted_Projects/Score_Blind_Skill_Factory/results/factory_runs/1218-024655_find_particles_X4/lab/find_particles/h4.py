"""h4: replay try3 _analyse on saved tiles (seed pickles from h1) with SOL_SPLIT swept; no twin needed."""
import sys, importlib.util, pickle, math
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t3", "results/factory_runs/1218-024655_find_particles_X4/loop4/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = int(sys.argv[1])
sols = [float(a) for a in sys.argv[2].split(",")]
hf = float(sys.argv[3]) if len(sys.argv) > 3 else 0.7
d = pickle.load(open(LAB + "h1_seed%d.pkl" % seed, "rb"))
tiles = [dict(ij=t[0], x=t[1].astype(float)) for t in d["tiles"]]
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
ox, oy = d["offset"]; T = d["T"]; cx, cy = d["x0y0"]
want = [p for p in T if lo <= p[2] <= hi and alo <= p[3] <= ahi]
mod.K_FALLBACK = float(d["res"]["halo_k_nm_per_um"])
mod.NECK_H_FINE_PX = hf


def f1_of(pos):
    used, tp = set(), 0
    found = [(float(v[0]) + ox, float(v[1]) + oy) for v in pos]
    for x, y in found:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p[0] - x, p[1] - y) <= 0.5 * p[2] + 5:
                used.add(i); tp += 1
                break
    P = tp / len(found) if found else 0.0
    R = tp / len(want) if want else 1.0
    return (2 * P * R / (P + R) if P + R else 0.0), len(found), tp


for s in sols:
    mod.SOL_SPLIT = s
    mod._N_SPLIT[0] = 0; mod._N_SPLIT_NONCONVEX[0] = 0
    res = mod._analyse(tiles, d["px"], 1024, cx, cy, d["params"]["size_nm"], d["params"]["aspect"], None, 3.3, 1.0, [], False)
    f1, nf, tp = f1_of(res["positions_nm"])
    print("seed %d sol_split %.2f hf %.2f: found %3d matched %3d / %3d F1 %.3f ndet %d extra cuts %d" % (seed, s, hf, nf, tp, len(want), f1, res["n_detected"], mod._N_SPLIT_NONCONVEX[0]), flush=True)
