import importlib.util
import math
import pickle
import sys
import warnings

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

warnings.filterwarnings('ignore')
LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk', sys.argv[1])
sk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sk)
r = pickle.load(open(LAB + 't2_e1_seed2.pkl', 'rb'))
im = [i for i in r['imgs'] if i['n'] == 1024][0]
a = im['img'].astype(float)
px = im['px']
dets = sk._detect_tile(a, px)
f = a / sk._bg(a)
r0, c0, w = 350, 350, 250
fig, ax = plt.subplots(1, 2, figsize=(16, 8))
ax[0].imshow(f[r0:r0 + w, c0:c0 + w], cmap='gray', vmin=0.9, vmax=1.08)
ax[1].imshow(f[r0:r0 + w, c0:c0 + w], cmap='gray', vmin=0.9, vmax=1.08)
for d in dets:
    if r0 <= d['row'] < r0 + w and c0 <= d['col'] < c0 + w:
        rad = d['deq'] / px / 2
        ax[1].add_patch(plt.Circle((d['col'] - c0, d['row'] - r0), rad, fill=False, ec='lime' if d['asp'] < 2 else 'orange'))
        ax[1].text(d['col'] - c0, d['row'] - r0 - rad - 2, '%.0f/%.1f' % (d['deq'], d['asp']), color='yellow', fontsize=7)
plt.tight_layout()
plt.savefig(LAB + 't2_view2.png', dpi=70)
