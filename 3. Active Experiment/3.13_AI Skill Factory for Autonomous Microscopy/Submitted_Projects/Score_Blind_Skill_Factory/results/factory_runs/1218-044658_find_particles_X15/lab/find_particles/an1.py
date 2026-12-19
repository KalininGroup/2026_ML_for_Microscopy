import pickle, sys, math
import numpy as np
LAB = "<repo>/results/factory_runs/1218-044658_find_particles_X15/lab/find_particles/"
seed = int(sys.argv[1])
pk = pickle.load(open(LAB + "exp1_%d.pkl" % seed, "rb"))
lo, hi = pk["params"]["size_nm"]; alo, ahi = pk["params"]["aspect"]
P = pk["particles"]
want = [p for p in P if lo <= p["D"] <= hi and alo <= p["a"] <= ahi]
print("n particles", len(P), "wanted", len(want), pk["info"]["n_kinds"], pk["info"]["coverage"])
det = np.array(pk["detections"])  # x, y, eqd, a, de, area, l, w, fill, depth
print("det rows", det.shape)
# true particle details
for p in sorted(want, key=lambda q: q["D"]):
    d = np.hypot(det[:, 0] - p["x"], det[:, 1] - p["y"])
    k = int(np.argmin(d))
    s = p["size"]
    print("W D=%5.1f a=%5.1f L=%6.1f d=%5.1f at (%6.0f,%6.0f) | nearest det %5.0f nm: D=%5.1f a=%5.1f l=%5.0f w=%4.0f fill=%.2f depth=%.1f %s" % (
        p["D"], p["a"], s.get("L", 0), s.get("d", 0), p["x"], p["y"], d[k], det[k, 2], det[k, 3], det[k, 6], det[k, 7], det[k, 8], det[k, 9],
        "MATCH" if d[k] <= 0.5 * p["D"] + 5 else ""))
