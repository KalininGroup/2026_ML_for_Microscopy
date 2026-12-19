import pickle
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "<repo>/results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
seed = int(sys.argv[1])
r = pickle.load(open(LAB + "exp1_seed%d.pkl" % seed, "rb"))
ox, oy = r["truth"]["offset_nm"]
x0, y0 = r["x0y0"]
M = np.array(r["out"]["image_to_stage"])
pxn = r["out"]["pixel_nm"]
tile0 = [t for t in r["tiles"] if t[0] == (0, 0)][0][1]
n = tile0.shape[0]
Minv = np.linalg.inv(M)
rows = []
for p in r["particles"]:
    v = np.array([p["x_nm"] - ox - x0 * 1e9, p["y_nm"] - oy - y0 * 1e9])
    pr, pc = (v @ Minv) / pxn + (n - 1) / 2.0
    if 34 < pr < n - 34 and 34 < pc < n - 34:
        a = p["size_nm"]
        asp = a["L"] / a["d"] if "L" in a else 1.0
        rows.append((p["material"], float(p["equivalent_diameter_nm"]), asp, pr, pc))
print(len(rows), "particles in tile 0")
mg = [q for q in rows if q[0] == "MgO" and 30 <= q[1] <= 80]
mg.sort(key=lambda q: q[1])
print(len(mg), "MgO 30-80")
sel = mg[:: max(1, len(mg) // 24)][:24]
fig, ax = plt.subplots(4, 6, figsize=(15, 10))
for a_, q in zip(ax.ravel(), sel):
    pr, pc = int(round(q[3])), int(round(q[4]))
    w = 32
    a_.imshow(tile0[pr - w:pr + w, pc - w:pc + w], cmap="gray", vmin=-0.06, vmax=0.06)
    a_.set_title("D=%.0f nm (%.0f px)" % (q[1], q[1] / pxn), fontsize=9)
    a_.axis("off")
plt.tight_layout()
plt.savefig(LAB + "crops_seed%d.png" % seed, dpi=70)
