"""offline sweep with the full 9-tile data: re-run _analyse on saved tiles with the gate off, apply gate / margin afterwards."""
import sys, importlib.util, pickle, math, itertools
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t1", "results/factory_runs/1218-024655_find_particles_X4/loop2/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "e2_seed%d.pkl" % seed, "rb"))
tiles = [dict(ij=t[0], x=t[1].astype(float)) for t in d["tiles"]]
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
ox, oy = d["offset"]
T = d["T"]
want = [(p[0], p[1], p[2]) for p in T if lo <= p[2] <= hi and alo <= p[3] <= ahi]
cx, cy = d["x0y0"]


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


for neck in (1.5, 1000.0):
    mod.NECK_H_PX = neck
    mod.SOL_MIN = 0.0
    res = mod._analyse(tiles, d["px"], 1024, cx, cy, (0.0, 1e9), (0.0, 1e9), debug=True)
    D = np.array(res["detections"])   # x, y, eqd, a, de, dA, L, W, dark, sol (skill frame; x already includes x0*1e9)
    for sol, scat in itertools.product([0.0, 0.85, 0.9, 0.93, 0.95], [1.0, 1.1, 1.2]):
        pos = []
        for r in D:
            asp_m = r[6] / max(r[7], 1e-6)
            if asp_m > mod.RULE["rod_asp"] and r[9] < sol:
                continue
            if lo / scat <= r[2] <= hi * scat and alo <= r[3] <= ahi and abs(r[0] - cx * 1e9) < 3000 and abs(r[1] - cy * 1e9) < 3000:
                pos.append([r[0], r[1]])
        f1, nf, tp = f1_of(pos)
        print("seed %d neck %6.1f SOL %.2f scat %.1f: found %3d matched %3d / %3d  F1 %.3f" % (seed, neck, sol, scat, nf, tp, len(want), f1))
