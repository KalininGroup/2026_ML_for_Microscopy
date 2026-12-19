import sys, importlib.util, pickle, math, collections
import numpy as np
from scipy import ndimage as ndi
LAB = '<repo>/results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SK = '<repo>/results/factory_runs/1218-025155_find_particles_X6/loop3/find_particles/try0/skill.py'
spec = importlib.util.spec_from_file_location('s0', SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

seed = int(sys.argv[1])
d = pickle.load(open(LAB + 'l3_seed%d.pkl' % seed, 'rb'))
big = np.load(LAB + 'l3_big%d.npy' % seed).astype(float)
res = d['res']; ps = d['ps']; truth = d['truth']
px = res['pixel_nm']; pref = res['pixel_ref_nm']
th = math.radians(res['axes_angle_deg'])
M = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
scale = px / pref
dd = np.array(res['register_shift_ref_px'])
cb_reg = (np.array([511.5, 511.5]) + dd) / scale
cb_ctr = np.array([2047.5, 2047.5])
ox, oy = truth['offset_nm']; cx, cy = truth['centre_nm']
f = big / mod._bg(big)
dev = 1.0 - ndi.gaussian_filter(f, 2.0)
sig = 1.4826 * np.median(np.abs(dev[::3, ::3] - np.median(dev[::3, ::3])))
print('sigma', sig)
rows = []
for p in ps:
    w = np.array([p['x_nm'] - ox - cx, p['y_nm'] - oy - cy])
    rows.append((p, w))


def sig_at(cb, sel):
    out = []
    for p, w in rows:
        if abs(w[0]) > 2900 or abs(w[1]) > 2900:
            continue
        pix = cb + M @ w / px
        r, c = int(round(pix[0])), int(round(pix[1]))
        if not (30 < r < 4066 and 30 < c < 4066):
            continue
        rad = max(1.0, 0.5 * p['equivalent_diameter_nm'] / px)
        h = int(max(2, min(rad * 0.7, 20)))
        v = dev[r - h:r + h + 1, c - h:c + h + 1]
        out.append((p, v.mean() / sig, dev[r, c] / sig))
    return out


for name, cb in (('reg', cb_reg), ('centre', cb_ctr)):
    o = sig_at(cb, None)
    z = np.array([x[1] for x in o])
    print(name, cb, 'n', len(o), 'median core z', np.median(z).round(2), 'frac z>3', (z > 3).mean().round(3))
o = sig_at(cb_reg if res.get('register_offset_from_frame_centre_nm', 0) < 600 else cb_reg, None)
by = collections.defaultdict(list)
for p, zc, z0 in o:
    de = p['equivalent_diameter_nm']
    b = 0 if de < 10 else 1 if de < 20 else 2 if de < 30 else 3 if de < 40 else 4 if de < 60 else 5 if de < 90 else 6
    asp = p['size_nm']['L'] / p['size_nm']['d'] if 'L' in p['size_nm'] else 1.0
    by[(p['population'], p['shape'], b)].append(zc)
print('population, shape, deq-bin(<10,<20,<30,<40,<60,<90,>=90): n, median z(core), frac z>3 , frac z>5')
for k in sorted(by):
    v = np.array(by[k])
    print(k, len(v), np.median(v).round(1), (v > 3).mean().round(2), (v > 5).mean().round(2))
# wanted only
w_ = [(p, zc) for p, zc, z0 in o if d['params']['size_nm'][0] <= p['equivalent_diameter_nm'] <= d['params']['size_nm'][1]
      and d['params']['aspect'][0] <= (p['size_nm']['L'] / p['size_nm']['d'] if 'L' in p['size_nm'] else 1.0) <= d['params']['aspect'][1]]
z = np.array([x[1] for x in w_])
print('wanted n', len(z), 'median z', np.median(z).round(1), 'pct z>3', (z > 3).mean().round(2), 'z>5', (z > 5).mean().round(2), 'z pct10/25/50/75/90', np.percentile(z, [10, 25, 50, 75, 90]).round(1))
print('example', ps[0])
pickle.dump(dict(w=[(p['x_nm'], p['y_nm'], p['equivalent_diameter_nm'], float(zc)) for p, zc in w_]), open(LAB + 'l3_an1_%d.pkl' % seed, 'wb'))
