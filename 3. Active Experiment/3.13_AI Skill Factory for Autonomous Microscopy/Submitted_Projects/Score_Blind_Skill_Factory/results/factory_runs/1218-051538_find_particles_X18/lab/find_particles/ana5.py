import pickle
import sys
import numpy as np

LAB = "<repo>/results/factory_runs/1218-051538_find_particles_X18/lab/find_particles/"
o = pickle.load(open(LAB + "exp1_311_432.pkl", "rb"))[int(sys.argv[1])]
par = o["params"]
lo, hi = par["size_nm"]
a_lo, a_hi = par["aspect"]
allp = o["allp"]
dets = np.array(o["dets"])        # x, y, eqd, a, de, area, l, w, fill, depth
fx = dets[:, 0] + o["ox"]; fy = dets[:, 1] + o["oy"]
tx = np.array([p[0] for p in allp]); ty = np.array([p[1] for p in allp])
td = np.array([p[2] for p in allp]); ta = np.array([p[3] for p in allp])
shape = [p[4] for p in allp]
sz = [p[5] for p in allp]
want = (td >= lo) & (td <= hi) & (ta >= a_lo) & (ta <= a_hi)
print("params", par, "n true wanted", want.sum(), "n dets", len(dets))
# for each wanted true particle: nearest detection within tolerance
print("--- wanted true particles and nearest detection (any class) ---")
nm = 0
miss = []
for i in np.nonzero(want)[0]:
    d = np.hypot(fx - tx[i], fy - ty[i])
    j = d.argmin()
    tol = 0.5 * td[i] + 5
    if d[j] <= tol:
        k = "HIT " if (lo <= dets[j, 2] <= hi and a_lo / 1.2 <= dets[j, 3] <= a_hi * 1.2) else "CUT "
    else:
        k = "NONE"
    miss.append((k, i, j, d[j]))
    if k != "HIT ":
        print(k, "true D %.1f a %.1f %s %s" % (td[i], ta[i], shape[i], {a: round(b, 1) for a, b in sz[i].items()}),
              "| nearest det dist %.0f D %.1f a %.1f l %.0f w %.0f fill %.2f" % (d[j], dets[j, 2], dets[j, 3], dets[j, 6], dets[j, 7], dets[j, 8]))
print("counts", {k: sum(1 for m in miss if m[0] == k) for k in ("HIT ", "CUT ", "NONE")})
# rod size measurement error for matched rods
hits = [(i, j) for k, i, j, d in miss if d <= 0.5 * td[i] + 5]
rows = []
for i, j in hits:
    if shape[i] in ("rod", "cylinder") or "L" in sz[i]:
        rows.append((td[i], dets[j, 2], ta[i], dets[j, 3], sz[i].get("L", 0), dets[j, 6], sz[i].get("d", 0), dets[j, 7]))
rows = np.array(rows)
if len(rows):
    print("rods matched to a det: n", len(rows))
    print("  D meas/true median %.2f  (p10 %.2f p90 %.2f)" % (np.median(rows[:, 1] / rows[:, 0]), *np.percentile(rows[:, 1] / rows[:, 0], [10, 90])))
    print("  aspect meas/true median %.2f (p10 %.2f p90 %.2f)" % (np.median(rows[:, 3] / rows[:, 2]), *np.percentile(rows[:, 3] / rows[:, 2], [10, 90])))
    print("  l meas/true L median %.2f (p10 %.2f p90 %.2f)" % (np.median(rows[:, 5] / rows[:, 4]), *np.percentile(rows[:, 5] / rows[:, 4], [10, 90])))
    print("  w meas / true d median %.2f (p10 %.2f p90 %.2f); w meas - d median %.1f nm" % (np.median(rows[:, 7] / rows[:, 6]), *np.percentile(rows[:, 7] / rows[:, 6], [10, 90]), np.median(rows[:, 7] - rows[:, 6])))
# false positives among returned
pos = np.array(o["pos"])
print("--- false positives (returned positions not matched) ---")
used = set()
fpl = []
px = pos[:, 0] + o["ox"]; py = pos[:, 1] + o["oy"]
for x, y in zip(px, py):
    hit = False
    for i in np.nonzero(want)[0]:
        if i not in used and np.hypot(tx[i] - x, ty[i] - y) <= 0.5 * td[i] + 5:
            used.add(i); hit = True; break
    if not hit:
        d = np.hypot(tx - x, ty - y); i = d.argmin()
        fpl.append((d[i], td[i], ta[i], shape[i]))
fpl = np.array([(a, b, c) for a, b, c, _ in fpl])
print("n FP", len(fpl))
shp = {}
for a, b, c, s in [(1, 1, 1, s) for s in []]:
    pass
