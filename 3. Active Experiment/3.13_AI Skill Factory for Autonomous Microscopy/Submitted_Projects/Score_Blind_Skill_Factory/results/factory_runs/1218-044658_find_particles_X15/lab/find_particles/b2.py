"""offline: relate the measured length of true wanted rods to their 3D orientation (which matrix axis is the rod axis?)"""
import pickle, sys, math
import numpy as np
LAB = "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles/"

for seed in (278, 482):
    pk = pickle.load(open(LAB + "exp1_%d.pkl" % seed, "rb"))
    lo, hi = pk["params"]["size_nm"]
    det = np.array(pk["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth
    rods = [p for p in pk["particles"] if p["raw"]["shape"] == "rod" and lo <= p["D"] <= hi]
    rows = []
    for p in rods:
        d = np.hypot(det[:, 0] - p["x"], det[:, 1] - p["y"])
        j = int(np.argmin(d))
        if d[j] > 15:
            continue
        L = p["raw"]["size_nm"]["L"]; dd = p["raw"]["size_nm"]["d"]
        M = np.array(p["raw"]["orientation_matrix"])
        rows.append((L, dd, M, det[j, 6], det[j, 7], det[j, 9], det[j, 5], p["D"]))
    print("seed", seed, "n", len(rows))
    # candidate axes: rows 0..2 and columns 0..2; theta = angle between axis and beam (z)
    for name, getter in [("row%d" % i, (lambda M, i=i: M[i])) for i in range(3)] + [("col%d" % i, (lambda M, i=i: M[:, i])) for i in range(3)]:
        err = []
        for L, dd, M, l, w, dep, area, D in rows:
            a = getter(M); a = a / np.linalg.norm(a)
            sinb = math.sqrt(max(0, 1 - a[2] ** 2))     # axis component in the image plane
            lp = L * sinb + dd * abs(a[2])
            err.append(l - lp)
        err = np.array(err)
        print(name, "rms err l-lpred %.1f  mean %.1f" % (np.sqrt((err ** 2).mean()), err.mean()))
