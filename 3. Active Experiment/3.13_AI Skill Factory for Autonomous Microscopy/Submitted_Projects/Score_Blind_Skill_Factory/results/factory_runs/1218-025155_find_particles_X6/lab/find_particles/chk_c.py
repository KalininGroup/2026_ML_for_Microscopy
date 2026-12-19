import pickle
import sys
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
r = pickle.load(open(LAB + sys.argv[1] + '.pkl', 'rb'))
for i, im in enumerate(r['imgs']):
    a = im['img']
    print(i, im['n'], im['t'], 'px %.3f' % im['px'], 'median %.0f min %.0f max %.0f dtype %s' % (np.median(a), a.min(), a.max(), a.dtype))
big = [i for i in r['imgs'] if i['n'] == 4096]
fig, ax = plt.subplots(1, len(big), figsize=(6 * len(big), 6))
for k, b in enumerate(big):
    a = ndi.gaussian_filter(b['img'][1000:2000, 1000:2000].astype(float), 1.0)
    med = np.median(a)
    ax[k].imshow(a / med, cmap='gray', vmin=0.9, vmax=1.05)
    f = b['img'].astype(float)
    print('big', k, 'global std/mean of 8x8 binned', (f[:4096, :4096].reshape(512, 8, 512, 8).mean((1, 3)).std() / f.mean()))
plt.tight_layout()
plt.savefig(LAB + sys.argv[1] + '_big.png', dpi=60)
