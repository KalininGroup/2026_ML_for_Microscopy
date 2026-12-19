"""Crop of seed-1 tile 0 (U=8 um) with wanted rods' centres and sizes drawn (centre marks only: orientation unknown)."""
import os, sys, math
os.environ["TAG"] = "e3"
os.environ["SEED"] = "1"
sys.path.insert(0, "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles")
from l4f import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

a = tiles[0]
lit = S._lit_mask(a)
r = np.where(lit, S._prep(a), 0.0)
g = ndi.gaussian_filter(r, 1.0)
pose = poses[0]
q = (tr[:, :2] - pose) @ Gn1.T
tcol, trow = q[:, 0] / px + 1023.5, q[:, 1] / px + 1023.5
asp = tr[:, 3]
dd_ = tr[:, 2] / (1.5 * np.maximum(asp, 1.0)) ** (1.0 / 3.0)
LL = asp * dd_
r0, c1, sz = 900, 900, 260
fig, ax = plt.subplots(1, 2, figsize=(18, 9))
for a_, show in zip(ax, (False, True)):
    a_.imshow(g[r0:r0 + sz, c1:c1 + sz], cmap="gray", vmin=-0.015, vmax=0.015, extent=(c1, c1 + sz, r0 + sz, r0))
    if show:
        for i in np.where(box)[0]:
            if r0 < trow[i] < r0 + sz and c1 < tcol[i] < c1 + sz:
                if asp[i] >= 3:
                    col = "lime" if (10 <= tr[i, 2] <= 30) else "orange"
                    a_.plot(tcol[i], trow[i], "+", color=col, ms=10)
                    a_.add_patch(plt.Circle((tcol[i], trow[i]), LL[i] / 2 / px, fill=False, color=col, lw=0.6))
                else:
                    a_.add_patch(plt.Circle((tcol[i], trow[i]), tr[i, 2] / 2 / px, fill=False, color="cyan", lw=0.6))
fig.savefig(LAB + "l4r2.png", dpi=60)
