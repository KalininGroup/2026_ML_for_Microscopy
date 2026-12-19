"""Crops of tile 0 of seed 238: true wanted rods (top rows) and true unwanted compact particles of 30-50 nm (bottom rows)."""
import pickle
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
d = pickle.load(open(LAB + "l3_seed238.pkl", "rb"))
out, rec, tr = d["out"], d["rec"], d["particles"]
pix = out["pixel_nm"]
I2S = np.array(out["image_to_stage"])
x0n, y0n = d["truth"]["centre_nm"]
img = rec[0]["data"].astype(float)
n = img.shape[0]
cen = (n - 1) / 2.0
Minv = np.linalg.inv(I2S)
bg = ndi.gaussian_filter(img, 40)
c = img / bg - 1
c = ndi.gaussian_filter(c, 0.7)
sel_w, sel_u = [], []
for p in tr:
    q = Minv @ np.array([p["x"] - x0n, p["y"] - y0n]) / pix + cen
    if 60 < q[0] < n - 60 and 60 < q[1] < n - 60:
        if 10 <= p["eqd"] <= 30 and p["asp"] >= 3:
            sel_w.append((q, p))
        elif p["asp"] < 1.6 and 30 <= p["eqd"] <= 60:
            sel_u.append((q, p))
print(len(sel_w), len(sel_u))
fig, axs = plt.subplots(4, 6, figsize=(18, 12))
for k, (lst, name) in enumerate(((sel_w[:12], "rod"), (sel_u[:12], "compact"))):
    for j, (q, p) in enumerate(lst):
        ax = axs[2 * k + j // 6, j % 6]
        x, y = int(round(q[0])), int(round(q[1]))
        h = 40
        ax.imshow(c[y - h:y + h, x - h:x + h], cmap="gray", vmin=-0.03, vmax=0.02)
        ax.set_title("%s eqd %.0f asp %.1f %s" % (name, p["eqd"], p["asp"], p["shape"]), fontsize=8)
        ax.axis("off")
plt.tight_layout()
plt.savefig(LAB + "m3_crops.png", dpi=60)
print("ok")
