"""k2: offline: for each wanted true particle, nearest detection (all kept objects, before class cut) and its estimated eqd / aspect."""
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
print("seed", seed, d["params"], "n truth", len(T), "n dets", len(dets))
want = [p for p in T if lo <= p["equivalent_diameter_nm"] <= hi and alo <= asp(p) <= ahi]
print("wanted", len(want))
rows = []
for p in want:
    dd = np.hypot(dets[:, 0] - p["x_nm"], dets[:, 1] - p["y_nm"])
    j = int(np.argmin(dd))
    tol = 0.5 * p["equivalent_diameter_nm"] + 5
    s = p["size_nm"]
    rows.append((p["shape"], p["equivalent_diameter_nm"], asp(p), s.get("d", s.get("a", s.get("diameter", 0))), s.get("L", 0), dd[j], tol, dets[j, 2], dets[j, 3], dets[j, 5], dets[j, 6], dets[j, 7], dets[j, 8]))
print("shape  trueD  trueA  d/a   L   | dist tol | est eqd est asp  dA   L    W   dark")
for r in sorted(rows, key=lambda r: -r[1]):
    print("%-6s %6.1f %5.1f %5.1f %6.1f | %6.1f %5.1f | %6.1f %5.2f %6.1f %6.1f %6.1f %5.2f %s" % (r + ("" if r[5] <= r[6] else "MISS",)))
