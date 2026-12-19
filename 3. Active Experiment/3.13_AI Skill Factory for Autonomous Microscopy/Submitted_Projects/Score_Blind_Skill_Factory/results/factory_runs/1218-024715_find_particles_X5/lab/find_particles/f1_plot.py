import json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
seed = int(sys.argv[1])
d = np.load(LAB + "f1_%d.npy" % seed)
J = json.load(open(LAB + "f1_%d.json" % seed))
last = J["last"]; px = J["px"]
cx, cy = last["centre_nm"]
parts = last["objects"]["particles"]
P = np.array([[p["x_nm"], p["y_nm"]] for p in parts])
E = np.array([p["equivalent_diameter_nm"] for p in parts])
n = d.shape[0]; f = 8
small = d.reshape(n // f, f, n // f, f).mean(axis=(1, 3))
bg = ndi.zoom(ndi.median_filter(small, size=9, mode="nearest"), f, order=1)
rel = d / bg - 1.0
cen = (n - 1) / 2
M = np.array([[0, 1], [1, 0]])
cr = ((P - np.array([cx, cy])) / px) @ M.T + cen
fig, ax = plt.subplots(1, 2, figsize=(18, 9))
sl = (slice(0, 512), slice(0, 512))
for a in ax:
    a.imshow(rel[sl], cmap="gray", vmin=-0.08, vmax=0.08)
ok = (cr[:, 0] < 512) & (cr[:, 1] < 512) & (cr[:, 0] >= 0) & (cr[:, 1] >= 0)
for (x, y), e in zip(cr[ok], E[ok]):
    ax[1].add_patch(plt.Circle((x, y), max(e / px / 2, 2), fill=False, color="lime" if 20 <= e <= 60 else "red", lw=0.8))
fig.savefig(LAB + "f1_plot_%d.png" % seed, dpi=70)
