"""Crops of the big frame with truth markers + per-particle contrast statistics (development only)."""
import sys
import warnings

import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles')
warnings.filterwarnings('ignore')
import an_a

seed = int(sys.argv[1])
res, rows, tr, T, tree = an_a.analyse(seed)
big, px, M, cb = an_a.geometry(res)
Minv = np.linalg.inv(M)
f = big / an_a.mod._bg(big)
dev = 1.0 - f
sm = ndi.gaussian_filter(dev, 1.0)
# truth to pixel coords: w = px * Minv @ (rc - cb) -> rc = cb + M @ w / px
RC = np.array([cb + M @ (T[i] / px) for i in range(len(T))])
cols = {'MgO cube': 'lime', 'Au sphere': 'red', 'ZnO rod': 'cyan'}
r0, c0 = int(cb[0]) - 300, int(cb[1]) - 300
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
for k in range(2):
    ax[k].imshow(ndi.gaussian_filter(f, 1.0)[r0:r0 + 600, c0:c0 + 600], cmap='gray', vmin=0.9, vmax=1.05)
for i, t in enumerate(tr):
    r, c = RC[i] - [r0, c0]
    if 0 <= r < 600 and 0 <= c < 600:
        rad = max(t['deq'] / 2 / px, 1.5)
        ax[1].add_patch(plt.Circle((c, r), rad, fill=False, color=cols[t['pop']], lw=0.8))
for d in rows:
    pass
plt.tight_layout()
plt.savefig(an_a.LAB + 'crop_seed%d.png' % seed, dpi=70)

# contrast statistics: mean of sm in radius 0.5*deq of the true centre, per population / size bin
yy, xx = np.mgrid[-30:31, -30:31]
for pop in ('MgO cube', 'Au sphere', 'ZnO rod'):
    out = []
    for i, t in enumerate(tr):
        if t['pop'] != pop or abs(T[i, 0]) > 2800 or abs(T[i, 1]) > 2800:
            continue
        r, c = np.round(RC[i]).astype(int)
        if r < 40 or c < 40 or r > big.shape[0] - 40 or c > big.shape[1] - 40:
            continue
        rad = max(0.35 * t['deq'] / px, 1.0)
        patch = dev[r - 30:r + 31, c - 30:c + 31]
        msk = (yy ** 2 + xx ** 2) <= rad ** 2
        out.append((t['deq'], float(patch[msk].mean())))
    out = np.array(out)
    for a, b in ((0, 10), (10, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 50), (50, 100)):
        k = (out[:, 0] >= a) & (out[:, 0] < b)
        if k.sum() > 3:
            print(seed, pop, '%d-%d n=%d  centre depth pct10/50/90: %s' % (a, b, k.sum(), np.percentile(out[k, 1], [10, 50, 90]).round(4)))
