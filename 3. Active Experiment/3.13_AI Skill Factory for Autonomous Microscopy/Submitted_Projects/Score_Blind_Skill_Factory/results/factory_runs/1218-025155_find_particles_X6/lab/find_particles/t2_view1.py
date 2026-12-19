import math
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
r = pickle.load(open(LAB + 't2_e1_seed2.pkl', 'rb'))
im = [i for i in r['imgs'] if i['n'] == 2048 and i['t'] == 3.0][0]
a = im['img'].astype(float)
px = im['px']
th = math.radians(6.23)
e1 = np.array([math.cos(th), math.sin(th)])
M = np.stack([e1, np.array([-e1[1], e1[0]])], axis=1)
T = np.array([(t['x'] - r['centre'][0], t['y'] - r['centre'][1]) for t in r['truth']])
c = (a.shape[0] - 1) / 2.0
P = (M @ T.T).T / px + c          # (row, col)
f = a / np.median(a)
r0, c0, w = 700, 700, 500
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
for k in range(2):
    ax[k].imshow(f[r0:r0 + w, c0:c0 + w], cmap='gray', vmin=0.9, vmax=1.08)
cols = {'MgO cube': 'r', 'Au sphere': 'c', 'ZnO rod': 'y'}
for p, t in zip(P, r['truth']):
    if r0 <= p[0] < r0 + w and c0 <= p[1] < c0 + w:
        ax[1].plot(p[1] - c0, p[0] - r0, 'o', mfc='none', mec=cols[t['pop']], ms=max(4, t['deq'] / px))
plt.tight_layout()
plt.savefig(LAB + 't2_view1.png', dpi=70)
print('ok')
