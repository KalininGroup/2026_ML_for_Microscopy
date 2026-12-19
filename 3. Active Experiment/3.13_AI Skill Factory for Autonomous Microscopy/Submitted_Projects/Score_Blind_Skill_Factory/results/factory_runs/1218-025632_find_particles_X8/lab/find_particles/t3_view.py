import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from factory.twin import bench

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
a = np.load(LAB + "t3diag_403.npy").astype(float)
px = 3.49041504
n = a.shape[0]
cx, cy = -1313.492280544793, 1733.3427331779721
Pm = np.array([[-0.9958, 0.0912], [-0.0912, -0.9958]])
g = ndi.gaussian_filter(a, 1.0) / ndi.gaussian_filter(a, 40) - 1
print("contrast percentiles (%)", np.percentile(g, [0.1, 1, 5, 50, 95, 99, 99.9]) * 100)
ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
r0, c0, w = 700, 700, 600
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
for k in (0, 1):
    ax[k].imshow(g[r0:r0 + w, c0:c0 + w], cmap="gray", vmin=-0.08, vmax=0.08)
# true particles by inverse mapping: q = -P X / px  (X = -px P^T q  ->  q = -(P X)/px)
for p in ps:
    X = np.array([p["x_nm"] - cx, p["y_nm"] - cy])
    q = -(Pm @ X) / px
    row, col = (n - 1) / 2 + q[0] - r0, (n - 1) / 2 + q[1] - c0
    if 0 <= row < w and 0 <= col < w:
        d = p["equivalent_diameter_nm"]
        ax[1].add_patch(plt.Circle((col, row), max(d / px / 2, 3), fill=False, color="lime" if "L" in p["size_nm"] else "cyan", lw=0.8))
ax[0].set_title("flat-fielded contrast, +-8%")
ax[1].set_title("true particles (lime = rods, cyan = round), P^T mapping")
plt.tight_layout()
plt.savefig(LAB + "t3_view.png", dpi=70)
