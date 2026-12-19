import pickle, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
px = 2.936
seed = 12
t = np.load(LAB + 'seed%d_tiles.npz' % seed)['tiles'].astype(float)
info = pickle.load(open(LAB + 'seed%d_info.pkl' % seed, 'rb'))
cx, cy = info['truth']['centre_nm']
a = t[0]
print('median', np.median(a), 'std/median', a.std() / np.median(a))
n = a.shape[0]
f = a / ndi.gaussian_filter(a, 40)
s = ndi.gaussian_filter(f, 1.5)
fig, ax = plt.subplots(1, 2, figsize=(18, 9))
for k, (r0, c0) in enumerate(((0, 0), (300, 300))):
    sub = s[r0:r0 + 512, c0:c0 + 512]
    ax[k].imshow(sub, cmap='gray', vmin=0.93, vmax=1.04, extent=(c0, c0 + 512, r0 + 512, r0))
    for p in info['particles']:
        r = (p['x'] - cx) / px + n / 2
        c = (p['y'] - cy) / px + n / 2
        if r0 <= r < r0 + 512 and c0 <= c < c0 + 512:
            col = {'cube': 'r', 'sphere': 'y', 'rod': 'c'}[p['shape']]
            ax[k].add_patch(plt.Circle((c, r), max(p['deq'] / px / 2, 1.5), fill=False, color=col, lw=0.8))
plt.tight_layout()
plt.savefig(LAB + 'v1_seed%d.png' % seed, dpi=60)
