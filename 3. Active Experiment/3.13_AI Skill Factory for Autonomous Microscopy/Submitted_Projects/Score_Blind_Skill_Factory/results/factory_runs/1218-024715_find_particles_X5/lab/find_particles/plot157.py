import json, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from factory.twin import bench
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
sk = bench()
o = json.load(open(LAB + "out_157.json"))
out, tr, par = o["out"], o["truth"], o["params"]
ox, oy = tr["offset_nm"]; cx, cy = tr["centre_nm"]
tcx, tcy = cx + ox, cy + oy
ps = sk._particles("MgO_Au_ZnO_powder", tcx - 3000, tcy - 3000, tcx + 3000, tcy + 3000)
want = [p for p in ps if par["size_nm"][0] <= p["equivalent_diameter_nm"] <= par["size_nm"][1]
        and par["aspect"][0] <= sk._aspect(p) <= par["aspect"][1]]
f = np.array(out["positions_nm"]) + np.array([ox, oy])
fig, ax = plt.subplots(figsize=(9, 9))
ax.scatter([p["x_nm"] for p in ps], [p["y_nm"] for p in ps], s=2, c="0.8")
cols = {"MgO": "tab:blue", "Au": "gold", "ZnO": "tab:green"}
for mat in cols:
    sel = [p for p in want if p["material"] == mat]
    ax.scatter([p["x_nm"] for p in sel], [p["y_nm"] for p in sel], s=18, facecolors="none", edgecolors=cols[mat], label="true " + mat + " %d" % len(sel))
ax.scatter(f[:, 0], f[:, 1], marker="x", c="r", s=25, label="found %d" % len(f))
ax.legend(); ax.set_aspect("equal")
plt.savefig(LAB + "plot157.png", dpi=70)
# nearest distance of found to wanted truth
d = [min(math.hypot(p["x_nm"] - x, p["y_nm"] - y) for p in want) for x, y in f]
print("median nearest-true distance", np.median(d), "frac < 30 nm", np.mean(np.array(d) < 30))
print("wanted by material", {m: sum(1 for p in want if p["material"] == m) for m in cols})
# which truth particles are matched
mt = {m: 0 for m in cols}
for p in want:
    if any(math.hypot(p["x_nm"] - x, p["y_nm"] - y) <= 0.5 * p["equivalent_diameter_nm"] + 5 for x, y in f):
        mt[p["material"]] += 1
print("matched by material", mt)
