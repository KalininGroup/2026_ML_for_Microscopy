"""Offline: what are the false positives? nearest true particle (any class) of every returned position."""
import sys, pickle, math
import numpy as np
LAB = "results/factory_runs/1218-044658_find_particles_X15/lab/find_particles/"
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "seed%d.pkl" % seed, "rb"))
lo, hi = d["params"]["size_nm"]; a_lo, a_hi = d["params"]["aspect"]
T = d["truth"]
tx = np.array([t[0] for t in T]); ty = np.array([t[1] for t in T])
pos = np.array(d["pos"])
det = d["det"]
print("seed", seed, d["params"], "returned", len(pos))
want = [i for i, t in enumerate(T) if lo <= t[2] <= hi and a_lo <= t[3] <= a_hi]
used = set(); fp = []
# match like the grader (in order)
for p in pos:
    hit = None
    for i in want:
        if i in used:
            continue
        if math.hypot(T[i][0] - p[0], T[i][1] - p[1]) <= 0.5 * T[i][2] + 5:
            hit = i; break
    if hit is None:
        dd = np.hypot(tx - p[0], ty - p[1]); j = int(np.argmin(dd))
        # measured values of that detection
        dets = np.array([x[:4] for x in det])
        k = int(np.argmin(np.hypot(dets[:, 0] - p[0], dets[:, 1] - p[1])))
        fp.append((dd[j], T[j][2], T[j][3], T[j][4], dets[k, 2], dets[k, 3]))
    else:
        used.add(hit)
print("false positives:", len(fp))
print("  nearest-true: dist | true D, aspect, shape | measured D, aspect")
for f in sorted(fp, key=lambda f: f[1]):
    print("  %6.1f | D %6.1f A %5.2f %-6s | D %6.1f A %5.2f" % f)
