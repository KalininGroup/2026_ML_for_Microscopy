"""k4: offline summary of where wanted particles are lost: not detected / detected but wrong class / returned."""
import sys, pickle, math
import numpy as np
LAB = "results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "k1_seed%d.pkl" % seed, "rb"))
ox, oy = d["offset"]
lo, hi = d["params"]["size_nm"]; alo, ahi = d["params"]["aspect"]


def asp(p):
    s = p["size_nm"]
    return s["L"] / max(s["d"], 1e-6) if "L" in s else 1.0


T = d["truth"]
dets = np.array([[v[0] + ox, v[1] + oy] + [float(x) for x in v[2:]] for v in d["dets"]])
want = [p for p in T if lo <= p["equivalent_diameter_nm"] <= hi and alo <= asp(p) <= ahi]
res = {"no_det": 0, "det_wrong_class": 0, "returned": 0}
bysh = {}
est_ratio = []
for p in want:
    tol = 0.5 * p["equivalent_diameter_nm"] + 5
    dd = np.hypot(dets[:, 0] - p["x_nm"], dets[:, 1] - p["y_nm"])
    near = np.nonzero(dd <= tol)[0]
    if len(near) == 0:
        k = "no_det"
    else:
        ok = any(lo <= dets[j, 2] <= hi and alo <= dets[j, 3] <= ahi for j in near)
        k = "returned" if ok else "det_wrong_class"
        if not ok:
            j = near[0]
            est_ratio.append((p["shape"], round(p["equivalent_diameter_nm"], 1), round(asp(p), 1), round(dets[j, 2], 1), round(dets[j, 3], 2), round(dets[j, 5], 1), round(dets[j, 6], 1), round(dets[j, 7], 1)))
    res[k] += 1
    bysh.setdefault(p["shape"], {}).setdefault(k, 0)
    bysh[p["shape"]][k] += 1
print("seed", seed, d["params"], "wanted", len(want), res)
print(bysh)
for e in sorted(est_ratio, key=lambda e: -e[1])[:40]:
    print("wrong class:", e, "(shape trueD trueA | est eqd, asp, dA, L, W)")
