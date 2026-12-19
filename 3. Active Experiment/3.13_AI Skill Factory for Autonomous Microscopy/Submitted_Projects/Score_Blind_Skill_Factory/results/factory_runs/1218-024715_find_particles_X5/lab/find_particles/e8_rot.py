import json, math
import numpy as np
from factory.twin import bench

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
sk = bench()
J = json.load(open(LAB + "e6_370.json"))
pos = np.array(J["out"]["positions_nm"])
rng = np.random.default_rng(370)
x0, y0 = rng.uniform(-2000, 2000), rng.uniform(-2000, 2000)
ps = sk._particles("MgO_Au_ZnO_powder", x0 - 3300, y0 - 3300, x0 + 3300, y0 + 3300)
P = np.array([[p["x_nm"], p["y_nm"]] for p in ps])
rel = pos - np.array([x0, y0])
best = None
for dang in np.arange(-8, 8.01, 0.25):
    c, s = math.cos(math.radians(dang)), math.sin(math.radians(dang))
    R = np.array([[c, -s], [s, c]])
    q = rel @ R.T + np.array([x0, y0])
    for sc in (0.9, 0.95, 1.0, 1.05, 1.1):
        qq = (q - np.array([x0, y0])) * sc + np.array([x0, y0])
        for ox in range(-60, 61, 10):
            for oy in range(-60, 61, 10):
                d = np.hypot(qq[:, None, 0] + ox - P[None, :, 0], qq[:, None, 1] + oy - P[None, :, 1]).min(axis=1)
                n = int((d < 20).sum())
                if best is None or n > best[0]:
                    best = (n, dang, sc, ox, oy)
print("best (n within 20nm, dang, scale, ox, oy):", best, "of", len(pos))
d = np.hypot(pos[:, None, 0] + 23 - P[None, :, 0], pos[:, None, 1] + 16 - P[None, :, 1]).min(axis=1)
print("no correction: within 20 nm:", int((d < 20).sum()))
