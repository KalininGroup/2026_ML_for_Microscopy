"""m4: crops of the three failure classes in tile 0 of seed 344: ZnO-rod FPs, merged (too big) wanted, fragmented (too small) wanted."""
import pickle
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
seed = 344
r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
ox, oy = r["truth"]["offset_nm"]; cx, cy = r["truth"]["centre_nm"]
x0, y0 = r["x0y0"]
M = np.array(r["out"]["image_to_stage"]); pxn = r["out"]["pixel_nm"]
tile0 = [t for t in r["tiles"] if t[0] == (0, 0)][0][1]
n = tile0.shape[0]
Minv = np.linalg.inv(M)
det = np.array(r["out"]["detections"])
lo, hi = r["params"]["size_nm"]


def asp(p):
    s = p["size_nm"]
    return s["L"] / max(s.get("d", 1.0), 1e-6) if "L" in s else 1.0


rows = {"zno": [], "big": [], "small": []}
for p in r["particles"]:
    X, Y = p["x_nm"] - ox, p["y_nm"] - oy
    v = np.array([X - x0 * 1e9, Y - y0 * 1e9])
    pr, pc = (v @ Minv) / pxn + (n - 1) / 2.0
    if not (40 < pr < n - 40 and 40 < pc < n - 40):
        continue
    D = float(p["equivalent_diameter_nm"])
    dd = np.hypot(det[:, 0] - X, det[:, 1] - Y); q = int(dd.argmin())
    tol = 0.5 * D + 5
    if dd[q] > tol:
        continue
    meas = det[q, 2]
    if p["population"] == "ZnO rod" and 25 < D < 40 and 55 < meas < 90 and det[q, 3] < 1.6:
        rows["zno"].append((pr, pc, D, meas, det[q, 3], p["population"]))
    if p["population"] == "MgO cube" and lo <= D <= hi and meas > D + 25:
        rows["big"].append((pr, pc, D, meas, det[q, 3], p["population"]))
    if p["population"] == "MgO cube" and lo <= D <= hi and meas < D - 15:
        rows["small"].append((pr, pc, D, meas, det[q, 3], p["population"]))
print({k: len(v) for k, v in rows.items()})
fig, ax = plt.subplots(3, 6, figsize=(15, 7.5))
for ri, k in enumerate(("zno", "big", "small")):
    for ci in range(6):
        a_ = ax[ri, ci]; a_.axis("off")
        if ci < len(rows[k]):
            pr, pc, D, meas, asp_, pop = rows[k][ci]
            pr, pc = int(round(pr)), int(round(pc)); w = 40
            a_.imshow(tile0[pr - w:pr + w, pc - w:pc + w], cmap="gray", vmin=-0.06, vmax=0.06)
            a_.set_title("%s true D %.0f meas %.0f asp %.1f" % (k, D, meas, asp_), fontsize=8)
plt.tight_layout(); plt.savefig(LAB + "m4_crops.png", dpi=70)
