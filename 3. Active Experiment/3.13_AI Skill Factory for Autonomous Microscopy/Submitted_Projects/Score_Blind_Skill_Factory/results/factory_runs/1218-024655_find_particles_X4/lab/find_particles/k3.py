"""k3: offline: for each RETURNED object (inside the class), the nearest true particle (any) and its type/size."""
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
tx = np.array([p["x_nm"] for p in T]); ty = np.array([p["y_nm"] for p in T])
dets = np.array([[v[0] + ox, v[1] + oy] + [float(x) for x in v[2:]] for v in d["dets"]])
ret = [r for r in dets if lo <= r[2] <= hi and alo <= r[3] <= ahi]
print("seed", seed, "returned", len(ret))
cnt = {}
rows = []
for r in ret:
    dd = np.hypot(tx - r[0], ty - r[1])
    j = int(np.argmin(dd)); p = T[j]
    tol = 0.5 * p["equivalent_diameter_nm"] + 5
    wanted = lo <= p["equivalent_diameter_nm"] <= hi and alo <= asp(p) <= ahi
    kind = "match" if (dd[j] <= tol and wanted) else ("near-other" if dd[j] <= tol else "nothing")
    cnt[kind] = cnt.get(kind, 0) + 1
    rows.append((kind, p["shape"], p["equivalent_diameter_nm"], asp(p), dd[j], r[2], r[3], r[5], r[6], r[7]))
print(cnt)
# among 'near-other': what are they
import collections
c2 = collections.Counter()
for k, sh, D, a, dist, e, ea, dA, L, W in rows:
    if k == "near-other":
        c2[(sh, "D<lo" if D < lo else ("D>hi" if D > hi else "Dok"), "asp<lo" if a < alo else ("asp>hi" if a > ahi else "aspok"))] += 1
print(c2)
for r in sorted(rows, key=lambda r: (r[0], r[1])):
    print("%-10s %-6s trueD %6.1f trueA %5.1f dist %6.1f | est %6.1f %5.2f dA %6.1f L %6.1f W %6.1f" % r)
