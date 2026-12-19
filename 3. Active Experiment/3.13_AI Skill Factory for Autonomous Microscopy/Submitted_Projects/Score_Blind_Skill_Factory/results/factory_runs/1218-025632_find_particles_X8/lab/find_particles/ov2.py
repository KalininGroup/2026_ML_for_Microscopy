import json
import numpy as np
from factory.twin import bench
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
a = np.load(LAB + "e2_a.npy")
cx, cy, px = 445.23, 1550.39, 2.936
ps = sk._particles("MgO_Au_ZnO_powder", cx - 1600, cy - 1600, cx + 1600, cy + 1600)
print(len(ps))
inview = [p for p in ps if abs(p["x_nm"] - cx) < 1500 and abs(p["y_nm"] - cy) < 1500]
print("in view", len(inview))
d = np.array([p["equivalent_diameter_nm"] for p in inview])
print("diam of in view", np.percentile(d, [0, 25, 50, 75, 100]))
print("pops", {k: sum(1 for p in inview if p["population"] == k) for k in set(p["population"] for p in inview)})
# biggest 10
for p in sorted(inview, key=lambda p: -p["equivalent_diameter_nm"])[:6]:
    print(p["population"], round(p["x_nm"]), round(p["y_nm"]), p["size_nm"], p["equivalent_diameter_nm"])
fig, ax = plt.subplots(1, 1, figsize=(10, 10))
g = ndi.gaussian_filter(a, 1.0)
ax.imshow(g, cmap="gray", extent=[cx - 1503, cx + 1503, cy + 1503, cy - 1503], vmin=np.percentile(g, 1), vmax=np.percentile(g, 99))
for p in inview:
    r = p["equivalent_diameter_nm"] / 2
    ax.add_patch(plt.Circle((p["x_nm"], p["y_nm"]), max(r, 8), fill=False, color="lime" if p["equivalent_diameter_nm"] > 20 else "yellow", lw=0.6))
ax.set_xlim(cx - 1503, cx + 1503)
ax.set_ylim(cy + 1503, cy - 1503)
fig.savefig(LAB + "ov2_full.png", dpi=100)
# zoom into the cube at about x=209,y=1563
fig, ax = plt.subplots(1, 1, figsize=(10, 10))
ax.imshow(g, cmap="gray", extent=[cx - 1503, cx + 1503, cy + 1503, cy - 1503], vmin=np.percentile(g, 1), vmax=np.percentile(g, 99))
for p in inview:
    r = p["equivalent_diameter_nm"] / 2
    ax.add_patch(plt.Circle((p["x_nm"], p["y_nm"]), max(r, 8), fill=False, color="lime" if p["equivalent_diameter_nm"] > 20 else "yellow", lw=0.8))
ax.set_xlim(cx - 700, cx + 100)
ax.set_ylim(cy + 100, cy - 700)
fig.savefig(LAB + "ov2_zoom.png", dpi=100)
