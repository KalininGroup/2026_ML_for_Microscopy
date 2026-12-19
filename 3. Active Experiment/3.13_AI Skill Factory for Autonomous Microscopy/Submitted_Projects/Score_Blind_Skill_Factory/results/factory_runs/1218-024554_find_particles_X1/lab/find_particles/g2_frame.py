"""g2: run the try0 skill (debug) on seeds; for blocks of the box find the displacement (true - detected) peak."""
import sys, json, math, pickle, importlib.util
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s0", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try0/skill.py")
s0 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s0)
sk = bench()
seeds = [int(a) for a in sys.argv[1:]]
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        res = s0.run(m, debug=True, **params)
        det = np.array(res["detections"])  # x, y (skill frame, nm), eqd, a, de, ...
        T = np.array([[p["x_nm"] - ox, p["y_nm"] - oy, p["equivalent_diameter_nm"]] for p in ps])
        print("seed", seed, params, "n_det", len(det), "n_true", len(T), "centre", cx, cy, "offset", ox, oy)
        pickle.dump(dict(res={k: v for k, v in res.items() if k != "tiles"}, T=T, ox=ox, oy=oy, cx=cx, cy=cy, params=params), open(LAB + "g2_%d.pkl" % seed, "wb"))
        # displacement histogram per 3x3 block of the box
        for bi in range(3):
            for bj in range(3):
                x_lo = cx - 3000 + bi * 2000; y_lo = cy - 3000 + bj * 2000
                sel = det[(det[:, 0] >= x_lo) & (det[:, 0] < x_lo + 2000) & (det[:, 1] >= y_lo) & (det[:, 1] < y_lo + 2000)]
                if len(sel) == 0:
                    print("block", bi, bj, "no det"); continue
                best = None
                H = {}
                for d in sel:
                    dd = T[:, :2] - d[:2]
                    near = np.hypot(dd[:, 0], dd[:, 1]) < 150
                    for v in dd[near]:
                        key = (int(round(v[0] / 10.0)), int(round(v[1] / 10.0)))
                        H[key] = H.get(key, 0) + 1
                if H:
                    # smooth: sum over 3x3 neighbours
                    sc = {}
                    for (a, b), c in H.items():
                        s = sum(H.get((a + i, b + j), 0) for i in (-1, 0, 1) for j in (-1, 0, 1))
                        sc[(a, b)] = s
                    kbest = max(sc, key=sc.get)
                    s0n = sum(H.get((i, j), 0) for i in (-1, 0, 1) for j in (-1, 0, 1))
                    print("block", bi, bj, "ndet", len(sel), "peak shift (true-det) nm", (kbest[0] * 10, kbest[1] * 10), "count", sc[kbest], "count at zero", s0n)
