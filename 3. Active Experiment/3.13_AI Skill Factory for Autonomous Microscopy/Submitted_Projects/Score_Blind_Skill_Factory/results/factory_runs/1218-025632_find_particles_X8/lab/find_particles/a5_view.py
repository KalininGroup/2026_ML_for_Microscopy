import sys
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
seed = int(sys.argv[1])
r0, c0, S = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
a = np.load(LAB + "t5run_%d.npy" % seed).astype(float)
T = np.load(LAB + "t5truth_%d.npy" % seed)
n = a.shape[0]
sb = 40
bg = ndi.gaussian_filter(a, sb)
r = a / bg - 1
rs = ndi.gaussian_filter(r, 1.0)
mad = 1.4826 * np.median(np.abs(rs - np.median(rs)))
print("mad", mad)
crop = rs[r0:r0 + S, c0:c0 + S]
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
for k, x in enumerate(ax):
    x.imshow(crop, cmap="gray", vmin=-8 * mad, vmax=8 * mad, extent=(c0, c0 + S, r0 + S, r0))
    sel = (T[:, 0] >= r0) & (T[:, 0] < r0 + S) & (T[:, 1] >= c0) & (T[:, 1] < c0 + S)
    if k == 1:
        for t in T[sel]:
            col = "lime" if t[4] > 0 else "cyan"
            x.plot(t[1], t[0], "o", mfc="none", mec=col, ms=max(6, t[2] / 1.745 * 1.2))
ax[0].set_title("seed %d crop (%d,%d) %d px; smoothed contrast +-8 sigma" % (seed, r0, c0, S))
plt.tight_layout()
plt.savefig(LAB + "a5_view_%d_%d_%d.png" % (seed, r0, c0), dpi=70)
# stats: contrast at wanted truth positions vs random
W = T[(T[:, 4] > 0) & (T[:, 0] > 20) & (T[:, 0] < n - 20) & (T[:, 1] > 20) & (T[:, 1] < n - 20)]
print("wanted in frame", len(W))
for s in (1.0, 1.5, 2.5, 4.0):
    z = ndi.gaussian_filter(r, s)
    m_ = 1.4826 * np.median(np.abs(z - np.median(z)))
    zz = z / m_
    vals = np.array([zz[int(round(t[0])) - 1:int(round(t[0])) + 2, int(round(t[1])) - 1:int(round(t[1])) + 2].min() for t in W])
    rng = np.random.default_rng(0)
    rr = rng.integers(20, n - 20, (2000, 2))
    rv = np.array([zz[i - 1:i + 2, j - 1:j + 2].min() for i, j in rr])
    print("sigma %.1f: wanted zmin pct(10,25,50,75,90) %s | random %s" % (
        s, np.round(np.percentile(vals, [10, 25, 50, 75, 90]), 1), np.round(np.percentile(rv, [10, 25, 50, 75, 90]), 1)))
# wanted truth stats
print("wanted d pct", np.percentile(W[:, 2], [0, 25, 50, 75, 100]), "asp pct", np.percentile(W[:, 3], [0, 25, 50, 75, 100]))
print("wanted L/px pct", np.percentile(W[:, 5] / 1.745, [0, 25, 50, 75, 100]), "w/px", np.percentile(W[:, 6] / 1.745, [0, 25, 50, 75, 100]))
