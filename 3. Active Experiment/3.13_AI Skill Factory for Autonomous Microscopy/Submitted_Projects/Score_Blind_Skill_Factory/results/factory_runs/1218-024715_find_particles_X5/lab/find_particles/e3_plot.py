import json, math, sys
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 157
J = json.load(open(LAB + f"e3_{seed}.json"))
ps = J["ps"]
tr = J["truth"]
tcx, tcy = tr["centre_nm"][0] + tr["offset_nm"][0], tr["centre_nm"][1] + tr["offset_nm"][1]
px = 2.9360339644
d0 = np.load(LAB + f"e3_{seed}_0.npy")
d1 = np.load(LAB + f"e3_{seed}_-1500.npy")


def flat(d):
    n = d.shape[0]
    f = 8
    small = d.reshape(n // f, f, n // f, f).mean(axis=(1, 3))
    bg = ndi.median_filter(small, size=9, mode="nearest")
    bg = ndi.zoom(bg, f, order=1)
    return d / bg - 1.0


rel0 = flat(d0)
sm = ndi.gaussian_filter(rel0, 2.0)
big = [p for p in ps if p["equivalent_diameter_nm"] > 40]
best = None
for ang in np.arange(0, 360, 1.0):
    for fl in (1, -1):
        for swap in (0,):
            ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
            sc = 0
            for p in big:
                dx, dy = p["x_nm"] - tcx, p["y_nm"] - tcy
                u, v = ca * dx + sa * dy, -sa * dx + ca * dy
                col, row = u / px + 511.5, fl * v / px + 511.5
                if 3 < col < 1020 and 3 < row < 1020:
                    sc += sm[int(row), int(col)]
            if best is None or sc < best[0]:
                best = (sc, ang, fl)
print("best", best)
_, ang, fl = best
ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
fig, axs = plt.subplots(1, 2, figsize=(20, 10))
for ax, d, t in ((axs[0], d0, "defocus 0"), (axs[1], d1, "defocus -1500")):
    ax.imshow(ndi.gaussian_filter(flat(d), 0.7), cmap="gray", vmin=-0.05, vmax=0.05)
    ax.set_title(t)
for p in ps:
    dx, dy = p["x_nm"] - tcx, p["y_nm"] - tcy
    u, v = ca * dx + sa * dy, -sa * dx + ca * dy
    col, row = u / px + 511.5, fl * v / px + 511.5
    r = 0.5 * p["equivalent_diameter_nm"] / px
    wanted = 20 <= p["equivalent_diameter_nm"] <= 60 and p["shape"] != "rod"
    for ax in axs:
        ax.add_patch(plt.Circle((col, row), r + 4, fill=False, color=("lime" if wanted else ("cyan" if p["shape"] == "rod" else "red")), lw=0.8))
plt.tight_layout()
plt.savefig(LAB + f"e3_overlay_{seed}.png", dpi=60)
