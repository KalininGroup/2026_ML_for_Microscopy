import sys, pickle, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
LAB = "results/factory_runs/1218-041416_find_particles_X12/lab/find_particles/"
seed = int(sys.argv[1])
o = pickle.load(open(LAB + "exp2_seed%d.pkl" % seed, "rb"))
ij, x = o["tiles"][0]
px = o["px"] * 1e9
x0, y0 = o["x0y0"][0] * 1e9, o["x0y0"][1] * 1e9
n = x.shape[0]
a, b = 0.9941, 0.1085
lo, hi = o["params"]["size_nm"]; alo, ahi = o["params"]["aspect"]
r0, c0 = 300, 300
sz = 300
s = ndi.gaussian_filter(x, 1.0)
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
for k, img in enumerate((x, s)):
    ax[k].imshow(img[r0:r0 + sz, c0:c0 + sz], cmap="gray", vmin=-0.12 if k else -0.2, vmax=0.06 if k else 0.2, extent=(c0, c0 + sz, r0 + sz, r0))
    for t in o["truth"]:
        vx, vy = t["x"] - x0, t["y"] - y0
        pr = (a * vx - b * vy) / px + (n - 1) / 2
        pc = (b * vx + a * vy) / px + (n - 1) / 2
        if r0 <= pr < r0 + sz and c0 <= pc < c0 + sz:
            wanted = lo <= t["D"] <= hi and alo <= t["asp"] <= ahi
            col = "lime" if wanted else "orange"
            ax[k].add_patch(plt.Circle((pc, pr), t["D"] / 2 / px, fill=False, color=col, lw=0.8))
            if k == 1:
                ax[k].text(pc, pr - t["D"] / 2 / px - 1, "%s %.0f" % (t["kind"][0], t["D"]), color=col, fontsize=6)
plt.tight_layout()
plt.savefig(LAB + "viz1_seed%d.png" % seed, dpi=70)
