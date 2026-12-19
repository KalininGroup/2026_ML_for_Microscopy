"""Offset field between multi-view candidates and nearest true particles (any size) for seeds 487 and 7."""
import json, math, sys
import numpy as np
sys.path.insert(0, "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles")
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
exec(open(LAB + "ana101.py").read().split("for seed in")[0])
for seed in (487, 7):
    kept, truth, params = load(seed)
    T = np.array([[t[0], t[1], t[2]] for t in truth])
    sel = [d for d in kept if not d.get("weak") and d["n_views"] >= 3 and d["z"] < -8]
    rows = []
    for d in sel:
        dist = np.hypot(T[:, 0] - d["x"], T[:, 1] - d["y"])
        j = int(np.argmin(dist))
        if dist[j] < 120:
            rows.append([d["x"], d["y"], d["x"] - T[j, 0], d["y"] - T[j, 1], dist[j]])
    R = np.array(rows)
    print("seed", seed, "n multi-view strong", len(sel), "with truth within 120 nm", len(R))
    print("  median dx, dy", np.median(R[:, 2]).round(1), np.median(R[:, 3]).round(1), "median dist", np.median(R[:, 4]).round(1))
    # linear model: d = a + B (x,y)
    A = np.c_[np.ones(len(R)), R[:, 0], R[:, 1]]
    for k, nm in ((2, "dx"), (3, "dy")):
        c, *_ = np.linalg.lstsq(A, R[:, k], rcond=None)
        print("  %s = %.1f + %.4f x + %.4f y" % (nm, c[0], c[1], c[2]))
    # by position quadrant
    for xs, xe in ((-3000, -1000), (-1000, 1000), (1000, 3000)):
        for ys, ye in ((-3000, -1000), (-1000, 1000), (1000, 3000)):
            q = R[(R[:, 0] >= xs) & (R[:, 0] < xe) & (R[:, 1] >= ys) & (R[:, 1] < ye)]
            if len(q) >= 3:
                print("   box x[%5d,%5d) y[%5d,%5d) n %3d  median dx %6.1f dy %6.1f" % (xs, xe, ys, ye, len(q), np.median(q[:, 2]), np.median(q[:, 3])))
