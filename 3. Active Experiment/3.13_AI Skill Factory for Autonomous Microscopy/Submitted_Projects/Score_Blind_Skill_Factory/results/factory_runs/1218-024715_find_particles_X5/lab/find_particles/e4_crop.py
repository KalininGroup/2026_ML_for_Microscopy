import json, math, sys
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
seed = int(sys.argv[1])
J = json.load(open(LAB + f"e4_{seed}.json"))
ps = J["ps"]; tr = J["truth"]
tcx, tcy = tr["centre_nm"][0] + tr["offset_nm"][0], tr["centre_nm"][1] + tr["offset_nm"][1]
px = 2.9360339644
ang, fl = 84.0, -1
ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))


def flat(d):
    n = d.shape[0]
    f = 8
    small = d.reshape(n // f, f, n // f, f).mean(axis=(1, 3))
    bg = ndi.median_filter(small, size=9, mode="nearest")
    bg = ndi.zoom(bg, f, order=1)
    return d / bg - 1.0


fig, axs = plt.subplots(1, 3, figsize=(24, 8))
for ax, k in zip(axs, ("c", "e", "f")):
    r = flat(np.load(LAB + f"e4_{seed}_{k}.npy"))[300:700, 300:700]
    s = r.std()
    ax.imshow(r, cmap="gray", vmin=-2.5 * s, vmax=2.5 * s, extent=(300, 700, 700, 300))
    ax.set_title(k)
    for p in ps:
        dx, dy = p["x_nm"] - tcx, p["y_nm"] - tcy
        u, v = ca * dx + sa * dy, -sa * dx + ca * dy
        col, row = u / px + 511.5, fl * v / px + 511.5
        if 300 < col < 700 and 300 < row < 700:
            rad = 0.5 * p["equivalent_diameter_nm"] / px
            ax.add_patch(plt.Circle((col, row), rad + 3, fill=False, color={"MgO": "lime", "Au": "yellow", "ZnO": "cyan"}[p["material"]], lw=0.7))
plt.tight_layout()
plt.savefig(LAB + f"e4_crop_{seed}.png", dpi=50)
