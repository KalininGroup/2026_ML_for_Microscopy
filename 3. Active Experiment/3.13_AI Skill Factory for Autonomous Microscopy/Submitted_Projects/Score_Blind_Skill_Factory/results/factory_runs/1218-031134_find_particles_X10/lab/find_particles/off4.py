"""Rod sizing study on seed 270 tiles (true centres used only to match detections to truth)."""
import importlib.util, math, sys
import numpy as np
from factory.twin import bench

LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_t1", "results/factory_runs/1218-031134_find_particles_X10/loop2/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
A = np.array([[0.1086, 0.9941], [0.9941, -0.1086]])
seed = int(sys.argv[1]); lo = float(sys.argv[2]); mod.ROD_FRAC = float(sys.argv[3])
z = np.load(LAB + "t3rec_seed%d.npz" % seed)
imgs, pix, cen_t, off, c0 = z["imgs"], z["pix"], z["centres"], z["offset"], z["centre"]
cx0, cy0 = c0 + off
allp = sk._particles("MgO_Au_ZnO_powder", cx0 - 3000, cy0 - 3000, cx0 + 3000, cy0 + 3000)
rods = [p for p in allp if p["population"] == "ZnO rod" and p["equivalent_diameter_nm"] >= 0.6 * lo]
R = np.array([[p["x_nm"], p["y_nm"]] for p in rods])
n = imgs.shape[1]; cc = (n - 1) / 2
rows = []
for k in range(len(imgs)):
    ds, s_px = mod._detect(imgs[k].astype(float), float(pix[k]), max(lo * 0.8, 3.0))
    for o in ds:
        if o["edge"] <= 1 or "major1" not in o:
            continue
        pos = cen_t[k] + pix[k] * (A @ np.array([o["x"] - cc, o["y"] - cc]))
        d = np.hypot(R[:, 0] - pos[0], R[:, 1] - pos[1]); j = int(np.argmin(d))
        p = rods[j]
        if d[j] <= 0.5 * p["equivalent_diameter_nm"] + 5:
            L1 = o["major1"] / 1.1547 * pix[k]; w1 = o["minor1"] / 1.1547 * pix[k]
            L0 = o["major"] / 1.1547 * pix[k]; w0 = o["minor"] / 1.1547 * pix[k]
            rows.append((p["size_nm"]["L"], p["size_nm"]["d"], L1, w1, L0, w0, o["depth"], p["equivalent_diameter_nm"]))
r = np.array(rows)
print("n matched rods with refined axes", len(r))
print("L1/L pct10/50/90", np.percentile(r[:, 2] / r[:, 0], [10, 50, 90]).round(2))
print("w1/d pct10/50/90", np.percentile(r[:, 3] / r[:, 1], [10, 50, 90]).round(2))
print("L0/L (heavy smoothing) pct10/50/90", np.percentile(r[:, 4] / r[:, 0], [10, 50, 90]).round(2))
print("w0/d (heavy smoothing) pct10/50/90", np.percentile(r[:, 5] / r[:, 1], [10, 50, 90]).round(2))
for lo_, hi_ in ((0, 40), (40, 60), (60, 100), (100, 300)):
    s = (r[:, 0] >= lo_) & (r[:, 0] < hi_)
    if s.sum() > 3:
        print("L in", lo_, hi_, "n", s.sum(), "L1/L", np.median(r[s, 2] / r[s, 0]).round(2), "w1/d", np.median(r[s, 3] / r[s, 1]).round(2),
              "L0/L", np.median(r[s, 4] / r[s, 0]).round(2), "w0/d", np.median(r[s, 5] / r[s, 1]).round(2))
