"""Offline check of _register_rot sign and accuracy on saved real frames (synthetic known rotation)."""
import importlib.util
import pickle
import sys
import time
import warnings

import numpy as np
from scipy import ndimage as ndi

warnings.filterwarnings('ignore')
LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SK = 'results/factory_runs/1218-025155_find_particles_X6/loop2/find_particles/try1/skill.py'
spec = importlib.util.spec_from_file_location('t1', SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seed = int(sys.argv[1])
res = pickle.load(open(LAB + 'A_seed%d.pkl' % seed, 'rb'))
ref = [r for r in res['imgs'] if r['n'] == 1024][0]
big = [r for r in res['imgs'] if r['n'] == 4096][0]
scale = big['px'] / ref['px']
t0 = time.time()
bz = ndi.zoom(ndi.gaussian_filter(big['img'].astype(float), 0.5 / scale), scale, order=1)
print('zoom', bz.shape, round(time.time() - t0, 1), 's')
rb, ib = mod._band(ref['img'].astype(float)), mod._band(bz)
t0 = time.time()
d, q, phi, q0 = mod._register_rot(rb, ib, 300)
print('real: d', d.round(1), 'q', round(q, 3), 'phi', round(phi, 2), 'q0', round(q0, 3), 'time', round(time.time() - t0, 1))
c_img = np.array([(ib.shape[0] - 1) / 2.0] * 2)
ctr = np.array([511.5, 511.5]) + d
for psi in (3.0, -4.0):
    R = mod._rot(psi)
    A = np.linalg.inv(R)
    rot = ndi.affine_transform(ib, A, offset=c_img - A @ c_img, order=1, mode='nearest')
    d2, q2, phi2, q02 = mod._register_rot(rb, rot, 300)
    expect_ctr = c_img + R @ (ctr - c_img)
    print('psi', psi, '-> phi', round(phi2, 2), 'q', round(q2, 3), 'q0', round(q02, 3), 'centre', (np.array([511.5, 511.5]) + d2).round(1),
          'expected centre', expect_ctr.round(1))
