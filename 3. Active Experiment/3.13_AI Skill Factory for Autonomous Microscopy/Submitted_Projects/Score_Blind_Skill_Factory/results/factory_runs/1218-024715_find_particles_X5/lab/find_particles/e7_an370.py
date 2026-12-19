import json, math
import numpy as np
from factory.twin import bench

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
sk = bench()
J = json.load(open(LAB + "e6_370.json"))
pos = np.array(J["out"]["positions_nm"])
rng = np.random.default_rng(370)
x0, y0 = rng.uniform(-2000, 2000), rng.uniform(-2000, 2000)
print("start stage guess", x0, y0)
ps = sk._particles("MgO_Au_ZnO_powder", x0 - 3200, y0 - 3200, x0 + 3200, y0 + 3200)
P = np.array([[p["x_nm"], p["y_nm"]] for p in ps])
for off in [(0, 0), (23, 16)]:
    d = np.hypot(pos[:, None, 0] + off[0] - P[None, :, 0], pos[:, None, 1] + off[1] - P[None, :, 1])
    nn = d.min(axis=1)
    idx = d.argmin(axis=1)
    print("offset", off, "returned", len(pos), "nearest true dist pct(10,25,50,75,90):", np.round(np.percentile(nn, [10, 25, 50, 75, 90]), 1))
    print("  within 30 nm of any true particle:", int((nn < 30).sum()), "; of which rods:", int(sum(1 for i, n in zip(idx, nn) if n < 30 and ps[i]["shape"] == "rod")))
# wanted truth
def aspect(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0
tw = [p for p in ps if 20 <= p["equivalent_diameter_nm"] <= 60 and aspect(p) >= 3.0 and abs(p["x_nm"] - x0) < 3000 and abs(p["y_nm"] - y0) < 3000]
print("true wanted", len(tw))
Pw = np.array([[p["x_nm"], p["y_nm"]] for p in tw])
d = np.hypot(pos[:, None, 0] - Pw[None, :, 0], pos[:, None, 1] - Pw[None, :, 1])
print("returned->wanted nearest pct", np.round(np.percentile(d.min(axis=1), [10, 25, 50, 75, 90]), 1))
# sizes of all rods in truth
rods = [p for p in ps if p["shape"] == "rod"]
print("rods total", len(rods), "L/d pct", np.round(np.percentile([aspect(p) for p in rods], [0, 25, 50, 75, 100]), 1),
      "eqd pct", np.round(np.percentile([p["equivalent_diameter_nm"] for p in rods], [0, 25, 50, 75, 100]), 1),
      "d pct", np.round(np.percentile([p["size_nm"]["d"] for p in rods], [0, 25, 50, 75, 100]), 1),
      "L pct", np.round(np.percentile([p["size_nm"]["L"] for p in rods], [0, 25, 50, 75, 100]), 1))
