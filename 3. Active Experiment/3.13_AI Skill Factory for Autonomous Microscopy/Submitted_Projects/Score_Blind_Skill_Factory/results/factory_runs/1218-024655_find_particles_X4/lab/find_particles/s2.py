"""for each wanted true particle: nearest raw detection (no gates) and its measurements."""
import sys, importlib.util, pickle, math
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t1", "results/factory_runs/1218-024655_find_particles_X4/loop2/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "e2_seed%d.pkl" % seed, "rb"))
tiles = [dict(ij=t[0], x=t[1].astype(float)) for t in d["tiles"]]
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]
ox, oy = d["offset"]; T = d["T"]; cx, cy = d["x0y0"]
want = [p for p in T if lo <= p[2] <= hi and alo <= p[3] <= ahi]
mod.RULE["rod_asp"] = 0.0; mod.RULE["l_max"] = 1e9; mod.SOL_MIN = 0.0; mod.SIZE_SCATTER = 1.0
res = mod._analyse(tiles, d["px"], 1024, cx, cy, (0.0, 1e9), (0.0, 1e9), debug=True)
D = np.array(res["detections"])  # x,y,eqd,a,de,dA,L,W,dark,sol
print("seed", seed, "n det", len(D), "want", len(want))
rows = []
for p in want:
    tx, ty = p[0] - ox, p[1] - oy
    dist = np.hypot(D[:, 0] - tx, D[:, 1] - ty)
    j = int(np.argmin(dist))
    tol = 0.5 * p[2] + 5
    # all detections within 2 tol
    near = np.nonzero(dist < 2.0 * tol)[0]
    rows.append((p[2], p[3], dist[j], tol, D[j, 5], D[j, 6], D[j, 7], D[j, 9], D[j, 8], len(near)))
rows = np.array(rows)
hit = rows[:, 2] <= rows[:, 3]
print("wanted with a detection within tolerance:", hit.sum(), "/", len(rows))
print("  D  asp  dist tol | dA  L  W  sol dark | n_near")
for r in rows[np.argsort(rows[:, 2])]:
    print("  %5.1f %4.1f %6.1f %5.1f | %5.1f %5.1f %5.1f %4.2f %5.2f | %d %s" % (*r, "" if r[2] <= r[3] else "MISS"))
# measured moments of hits
h = rows[hit]
print("hits: L/W median %.2f, W median %.1f, L median %.1f, sol median %.2f" % (np.median(h[:, 5] / h[:, 6]), np.median(h[:, 6]), np.median(h[:, 5]), np.median(h[:, 7])))
