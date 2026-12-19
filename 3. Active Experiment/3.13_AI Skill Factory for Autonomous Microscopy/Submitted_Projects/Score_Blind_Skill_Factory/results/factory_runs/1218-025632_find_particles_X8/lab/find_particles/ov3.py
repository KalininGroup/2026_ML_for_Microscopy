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
n = a.shape[0]
ps = sk._particles("MgO_Au_ZnO_powder", cx - 1600, cy - 1600, cx + 1600, cy + 1600)
inview = [p for p in ps if abs(p["x_nm"] - cx) < 1450 and abs(p["y_nm"] - cy) < 1450]
g = ndi.gaussian_filter(a, 1.5)
g = g / ndi.uniform_filter(g, 101) - 1
sig = 1.4826 * np.median(np.abs(g - np.median(g)))
best = None
for swap in (0, 1):
    for sx in (1, -1):
        for sy in (1, -1):
            sc = []
            for p in inview:
                dx, dy = (p["x_nm"] - cx) / px, (p["y_nm"] - cy) / px
                if swap:
                    dx, dy = dy, dx
                col, row = (n - 1) / 2 + sx * dx, (n - 1) / 2 + sy * dy
                c, r = int(round(col)), int(round(row))
                if 3 <= c < n - 3 and 3 <= r < n - 3:
                    sc.append((g[r - 1:r + 2, c - 1:c + 2].mean() / sig, p["equivalent_diameter_nm"]))
            sc = np.array(sc)
            big = sc[sc[:, 1] > 30]
            print("swap", swap, "sx", sx, "sy", sy, "mean z all %.2f  big(>30nm) %.2f" % (sc[:, 0].mean(), big[:, 0].mean()))
            if best is None or big[:, 0].mean() < best[0]:
                best = (big[:, 0].mean(), swap, sx, sy)
print("best", best)
_, swap, sx, sy = best
res = []
for p in inview:
    dx, dy = (p["x_nm"] - cx) / px, (p["y_nm"] - cy) / px
    if swap:
        dx, dy = dy, dx
    c, r = int(round((n - 1) / 2 + sx * dx)), int(round((n - 1) / 2 + sy * dy))
    if 3 <= c < n - 3 and 3 <= r < n - 3:
        res.append((p["equivalent_diameter_nm"], p["population"], g[r - 1:r + 2, c - 1:c + 2].mean() / sig))
res = np.array([(r[0], r[2]) for r in res])
for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 45), (45, 100)):
    s = res[(res[:, 0] >= lo) & (res[:, 0] < hi)]
    print("diam %d-%d n=%d mean z %.2f  frac z<-2: %.2f" % (lo, hi, len(s), s[:, 1].mean(), (s[:, 1] < -2).mean()))
fig, ax = plt.subplots(1, 1, figsize=(10, 10))
ax.imshow(g, cmap="gray", vmin=-4 * sig, vmax=4 * sig)
for p in inview:
    dx, dy = (p["x_nm"] - cx) / px, (p["y_nm"] - cy) / px
    if swap:
        dx, dy = dy, dx
    c, r = (n - 1) / 2 + sx * dx, (n - 1) / 2 + sy * dy
    ax.add_patch(plt.Circle((c, r), max(p["equivalent_diameter_nm"] / px, 6) * 0.8, fill=False, color="lime", lw=0.5))
ax.set_xlim(200, 700)
ax.set_ylim(700, 200)
fig.savefig(LAB + "ov3_zoom.png", dpi=100)
