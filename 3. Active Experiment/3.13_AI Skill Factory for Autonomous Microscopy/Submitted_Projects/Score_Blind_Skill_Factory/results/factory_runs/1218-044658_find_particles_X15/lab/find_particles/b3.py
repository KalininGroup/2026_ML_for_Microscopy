"""offline: how well do depth / width and area predict the true tilt of a rod?"""
import pickle, sys, math
import numpy as np
LAB = "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles/"

for seed in (278, 482):
    pk = pickle.load(open(LAB + "exp1_%d.pkl" % seed, "rb"))
    lo, hi = pk["params"]["size_nm"]
    det = np.array(pk["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth
    rods = [p for p in pk["particles"] if p["raw"]["shape"] == "rod" and lo <= p["D"] <= hi]
    print("seed", seed)
    print("  cosb   L    d   |  l     w   depth  depth/w  area  fill  mD | l/pred  1/sinb")
    rows = []
    for p in rods:
        d = np.hypot(det[:, 0] - p["x"], det[:, 1] - p["y"])
        j = int(np.argmin(d))
        if d[j] > 15:
            continue
        L = p["raw"]["size_nm"]["L"]; dd = p["raw"]["size_nm"]["d"]
        M = np.array(p["raw"]["orientation_matrix"])
        cb = abs(M[2, 2]); sb = math.sqrt(1 - cb * cb)
        lp = L * sb + dd * cb
        rows.append((cb, L, dd, det[j, 6], det[j, 7], det[j, 9], det[j, 5], det[j, 8], det[j, 2], lp, sb))
    rows.sort()
    for r in rows:
        cb, L, dd, l, w, dep, area, fill, mD, lp, sb = r
        print(" %5.2f %5.0f %4.1f | %5.1f %5.1f %6.1f %7.3f %6.0f %4.2f %5.1f | %5.2f %5.2f" % (cb, L, dd, l, w, dep, abs(dep) / w, area, fill, mD, l / lp, 1 / sb))
    arr = np.array(rows)
    print("  corr(|depth|/w, 1/sinb) = %.2f" % np.corrcoef(np.abs(arr[:, 5]) / arr[:, 4], 1 / arr[:, 10])[0, 1])
