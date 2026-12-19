import sys, importlib.util, pickle, math, collections
import numpy as np
from scipy import ndimage as ndi
LAB = '<repo>/results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SK = '<repo>/results/factory_runs/1218-025155_find_particles_X6/loop3/find_particles/try0/skill.py'
spec = importlib.util.spec_from_file_location('s0', SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = 291
d = pickle.load(open(LAB + 'l3_seed%d.pkl' % seed, 'rb'))
big = np.load(LAB + 'l3_big%d.npy' % seed).astype(float)
res = d['res']; ps = d['ps']; truth = d['truth']
px = res['pixel_nm']
th = math.radians(res['axes_angle_deg'])
M = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
ox, oy = truth['offset_nm']; cx, cy = truth['centre_nm']
cb = np.array([2038.0, 2048.0])
f = big / mod._bg(big)
sel = []
for p in ps:
    w = np.array([p['x_nm'] - ox - cx, p['y_nm'] - oy - cy])
    if abs(w[0]) > 2900 or abs(w[1]) > 2900:
        continue
    pix = cb + M @ w / px
    r, c = int(round(pix[0])), int(round(pix[1]))
    if 40 < r < 4056 and 40 < c < 4056:
        sel.append((p, r, c))
wanted = [(p, r, c) for p, r, c in sel if 40 <= p['equivalent_diameter_nm'] <= 120 and p.get('shape') != 'rod']
print('n sel', len(sel), 'wanted', len(wanted))
rng = np.random.default_rng(0)
rr = rng.integers(60, 4036, 3000); cc = rng.integers(60, 4036, 3000)
for s in (2, 3, 4, 6, 8, 12):
    dev = 1.0 - ndi.gaussian_filter(f, s)
    sg = 1.4826 * np.median(np.abs(dev[::3, ::3] - np.median(dev[::3, ::3])))
    # signal = max over 5x5 window around the predicted centre (position error tolerance)
    zs = []
    for p, r, c in wanted:
        zs.append(dev[r - 3:r + 4, c - 3:c + 4].max() / sg)
    zr = np.array([dev[a - 3:a + 4, b - 3:b + 4].max() / sg for a, b in zip(rr, cc)])
    z = np.array(zs)
    print('sigma', s, 'noise', round(sg, 5), 'wanted z pct 10/25/50/75', np.percentile(z, [10, 25, 50, 75]).round(1),
          'frac>4', (z > 4).mean().round(2), '| random-place frac>4', (zr > 4).mean().round(3), 'pct50 random', np.median(zr).round(1))
    # by size
    for lo, hi in ((40, 60), (60, 120)):
        zz = np.array([dev[r - 3:r + 4, c - 3:c + 4].max() / sg for p, r, c in wanted if lo <= p['equivalent_diameter_nm'] < hi])
        if len(zz):
            print('    deq', lo, hi, 'n', len(zz), 'median z', np.median(zz).round(1), 'frac>4', (zz > 4).mean().round(2))
# texture: autocorrelation of the noise: noise std vs sigma
