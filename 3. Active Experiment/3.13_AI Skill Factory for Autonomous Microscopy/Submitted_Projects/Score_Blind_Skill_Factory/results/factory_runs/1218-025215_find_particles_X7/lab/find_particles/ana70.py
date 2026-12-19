"""Look at the rim signal in the captured tiles of seed 257. usage: ana70.py seed"""
import sys, json
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
seed = int(sys.argv[1])
T = np.load(LAB + "exp70_s%d_tiles.npy" % seed)
J = json.load(open(LAB + "exp70_s%d.json" % seed))
keys = J["keys"]
dets = np.array(J["dets"])
print(T.shape, dets.shape)
SIG = 8.0
fig, ax = plt.subplots(2, 5, figsize=(25, 10))
for k in range(T.shape[0]):
    img = T[k].astype(float)
    s = ndi.gaussian_filter(img, SIG, mode="nearest")
    mean = s.mean()
    gy, gx = np.gradient(s / mean)
    g = np.hypot(gx, gy)
    print(k, "mean", mean, "G median %.5f p90 %.5f p99 %.5f max %.5f" % (np.median(g), np.percentile(g, 90), np.percentile(g, 99), g.max()))
    lo, hi = np.percentile(s, [1, 99])
    ax[0, k].imshow(s, cmap="gray", vmin=lo, vmax=hi)
    ax[1, k].imshow(g, cmap="viridis", vmax=np.percentile(g, 99.5))
    sel = dets[:, keys.index("tile")] == k
    ax[0, k].plot(dets[sel, keys.index("col")], dets[sel, keys.index("row")], "r.", ms=2)
plt.tight_layout()
plt.savefig(LAB + "ana70_s%d.png" % seed, dpi=50)
