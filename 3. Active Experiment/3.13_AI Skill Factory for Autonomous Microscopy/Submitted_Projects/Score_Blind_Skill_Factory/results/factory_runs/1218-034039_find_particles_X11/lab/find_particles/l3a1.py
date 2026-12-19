import sys, importlib.util
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk3", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try0/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
d = np.load(LAB + "l3e1_seed204.npz")
tr = d["truth"]
print("truth n", len(tr), "d percentiles", np.percentile(tr[:, 2], [5, 25, 50, 75, 95]), "aspect", np.percentile(tr[:, 3], [5, 50, 95]))
want = (tr[:, 2] >= 10) & (tr[:, 2] <= 30) & (tr[:, 3] >= 1) & (tr[:, 3] <= 1.6)
print("wanted", want.sum())
px = 2.70465353
fig, ax = plt.subplots(2, 4, figsize=(20, 10))
for i, nm in enumerate(["skill", "less1500", "more1500", "zero"]):
    im = d["t11_" + nm]
    r = S._prep(im)
    g = ndi.gaussian_filter(r, 1.0)
    lit = S._lit_mask(im)
    gl = g[lit]
    sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
    z = -g / sg
    print(nm, "noise", sg, "p99.9 z", np.percentile(z[lit], 99.9), "n z>4 px", int((z[lit] > 4).sum()), "n z>3", int((z[lit] > 3).sum()),
          "min", g[lit].min(), "frac lit", lit.mean())
    ax[0, i].imshow(g[500:1100, 500:1100], cmap="gray", vmin=-0.012, vmax=0.012)
    ax[0, i].set_title(nm + " sg=%.5f" % sg)
    # large-scale structure
    gb = ndi.gaussian_filter(r, 6.0)
    ax[1, i].imshow(gb, cmap="gray", vmin=-0.004, vmax=0.004)
    ax[1, i].set_title("sigma 6 px")
plt.tight_layout(); plt.savefig(LAB + "l3a1_crops.png", dpi=60)
# truth positions of wanted particles in the 11kx tile frame are unknown (frame offset); just plot the truth density
a20 = d["a20"]
fig, ax = plt.subplots(1, 2, figsize=(14, 7))
g20 = ndi.gaussian_filter(S._prep(a20), 1.0)
ax[0].imshow(g20, cmap="gray", vmin=-0.03, vmax=0.03)
ax[1].scatter(tr[want, 0], tr[want, 1], s=2)
ax[1].set_aspect("equal")
plt.savefig(LAB + "l3a1_a20.png", dpi=60)
