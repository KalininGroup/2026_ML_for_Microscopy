"""tile-0 only: wanted rods inside tile 0; detection within tolerance? gallery of missed ones."""
import pickle, math, importlib.util
import numpy as np
from scipy import ndimage as ndi
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk2', 'results/factory_runs/1218-024614_find_particles_X2/loop2/find_particles/try2/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = 273
D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); P = D['params']; tr = D['truth']
x0, y0 = D['x0y0']; px = D['px']; pxn = px * 1e9; n = 1024
R = np.array(D['res']['image_to_stage']).T
img = np.asarray(D['tiles'][0][1], dtype=np.float64)
want = [t for t in tr if P['size_nm'][0] <= t['d'] <= P['size_nm'][1] and P['aspect'][0] <= t['a'] <= P['aspect'][1]]
rel = np.array([[w['x'] - x0 * 1e9, w['y'] - y0 * 1e9] for w in want])
pix = rel @ np.linalg.inv(R.T) / pxn + (n - 1) / 2.0
dets = mod._detect(img, px)
dd = np.array([[d[0], d[1]] for d in dets])
s = ndi.gaussian_filter(img, 1.0); r = s - ndi.gaussian_filter(s, 12.0)
sig = 1.4826 * np.median(np.abs(r - np.median(r)))
inside = [(i, p) for i, p in enumerate(pix) if 20 < p[0] < n - 20 and 20 < p[1] < n - 20]
miss = []; hit = 0
for i, p in inside:
    tol = (0.5 * want[i]['d'] + 5) / pxn
    dist = np.hypot(dd[:, 0] - p[0], dd[:, 1] - p[1]).min()
    r0, c0 = int(p[0]), int(p[1])
    patch = r[max(0, r0 - 12):r0 + 13, max(0, c0 - 12):c0 + 13]
    if dist <= tol: hit += 1
    else: miss.append((i, p, dist * pxn, patch.min() / sig, np.abs(patch).max() / sig))
print('in tile0', len(inside), 'hit', hit, 'miss', len(miss))
for i, p, dist, mn, mx in miss:
    print(' miss d=%.1f nearest det %.0f nm, min %.1f sigma, max|r| %.1f sigma' % (want[i]['d'], dist, mn, mx))
fig, axs = plt.subplots(3, 6, figsize=(18, 9))
for a_, (i, p, dist, mn, mx) in zip(axs.ravel(), miss[:18]):
    r0, c0 = int(p[0]), int(p[1])
    a_.imshow(img, cmap='gray', vmin=-0.06, vmax=0.06)
    a_.set_xlim(c0 - 40, c0 + 40); a_.set_ylim(r0 + 40, r0 - 40)
    a_.add_patch(plt.Circle((p[1], p[0]), 0.5 * want[i]['d'] / pxn + 5 / pxn, fill=False, color='lime', lw=0.8))
    sel = np.hypot(dd[:, 0] - p[0], dd[:, 1] - p[1]) < 60
    a_.plot(dd[sel, 1], dd[sel, 0], 'r+', ms=9)
    a_.set_title('d=%.0f a=%.1f det %.0fnm' % (want[i]['d'], want[i]['a'], dist), fontsize=8)
plt.tight_layout(); plt.savefig(LAB + 't3_miss.png', dpi=65)
