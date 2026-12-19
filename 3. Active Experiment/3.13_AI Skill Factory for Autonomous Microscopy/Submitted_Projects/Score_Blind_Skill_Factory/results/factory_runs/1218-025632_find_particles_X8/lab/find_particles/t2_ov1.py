import math, sys
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from factory.twin import bench

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
a = np.load(LAB + "t2e1_4096_8300.npy").astype(float)
n = a.shape[0]
px, cx, cy = 1.745, 810.7, 1290.8
mir, th, shift = -1, 83.75, np.array([5.73, 4.27])
t = math.radians(th)
R = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]) @ np.diag([1, mir])
# image (nm rel centre) q = R^-1? we fitted q_true = R @ bn - shift  => bn = R^T (q_true + shift)
ps = sk._particles("MgO_Au_ZnO_powder", cx - 3500, cy - 3500, cx + 3500, cy + 3500)
g = ndi.gaussian_filter(a, 1.0)
r = g / ndi.gaussian_filter(a, 40) - 1
sig = 1.4826 * np.median(np.abs(r - np.median(r)))
r0, c0, w = 1700, 1700, 500
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
for k, (ss, ttl) in enumerate(((1.0, "sigma1"), (2.0, "sigma2"))):
    gg = ndi.gaussian_filter(a, ss)
    rr = gg / ndi.gaussian_filter(a, 40) - 1
    ax[k].imshow(rr[r0:r0 + w, c0:c0 + w], cmap="gray", vmin=-4 * sig, vmax=4 * sig, extent=(c0, c0 + w, r0 + w, r0))
    for p in ps:
        q = np.array([p["x_nm"] - cx, p["y_nm"] - cy]) + shift
        b = R.T @ q / px
        col, row = (n - 1) / 2 + b[0], (n - 1) / 2 + b[1]
        d = p["equivalent_diameter_nm"]
        if c0 < col < c0 + w and r0 < row < r0 + w:
            wanted = 10 <= d <= 30 and ("L" not in p["size_nm"] or p["size_nm"]["L"] / p["size_nm"]["d"] <= 1.6)
            ax[k].add_patch(plt.Circle((col, row), max(d / px / 2, 3) * 1.4, fill=False, color="lime" if wanted else "red", lw=0.6))
    ax[k].set_title(ttl)
fig.savefig(LAB + "t2_ov1.png", dpi=70)
print("pop of wanted-ish:", {p["population"] for p in ps})
