"""offline: for each wanted true particle (278 / 482), find the nearest saved detection and show measured D, aspect, l, w."""
import pickle, sys, math
import numpy as np
LAB = "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles/"

for seed in (278, 482):
    pk = pickle.load(open(LAB + "exp1_%d.pkl" % seed, "rb"))
    lo, hi = pk["params"]["size_nm"]; alo, ahi = pk["params"]["aspect"]
    det = np.array(pk["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth
    ps = [p for p in pk["particles"] if lo <= p["D"] <= hi and alo <= p["a"] <= ahi]
    print("seed", seed, "true wanted", len(ps), "detections", len(det), pk["det"])
    pos = np.array(pk["positions"])
    used = set()
    rows = []
    for p in ps:
        d = np.hypot(det[:, 0] - p["x"], det[:, 1] - p["y"])
        j = int(np.argmin(d))
        tol = 0.5 * p["D"] + 5
        # was a returned position matched?
        ret = [q for q in pos if math.hypot(q[0] - p["x"], q[1] - p["y"]) <= tol]
        rows.append((p["D"], p["a"], p["size"], d[j], det[j, 2], det[j, 3], det[j, 6], det[j, 7], det[j, 8], len(ret) > 0, tol))
    print(" trueD trueA  size(L,d)   dist  measD measA   l     w   fill ret tol")
    for r in sorted(rows, key=lambda r: r[9]):
        print("%6.1f %5.1f  %-22s %6.1f %6.1f %5.2f %6.1f %5.1f %4.2f %s %5.1f" % (r[0], r[1], str(r[2]), r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10]))
