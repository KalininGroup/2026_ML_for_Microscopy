import sys, importlib.util, pickle, math
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve
LAB = '<repo>/results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SK = '<repo>/results/factory_runs/1218-025155_find_particles_X6/loop3/find_particles/try0/skill.py'
spec = importlib.util.spec_from_file_location('s0', SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = pickle.load(open(LAB + 'l3_seed%d.pkl' % seed, 'rb'))
big = np.load(LAB + 'l3_big%d.npy' % seed).astype(float)
res = d['res']; ps = d['ps']; truth = d['truth']
px = res['pixel_nm']
th = math.radians(res['axes_angle_deg'])
M = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
ox, oy = truth['offset_nm']; cx, cy = truth['centre_nm']
f = big / mod._bg(big)
dev = 1.0 - ndi.gaussian_filter(f, 2.0)
dev = dev[::2, ::2]   # 2x binned (3.96 nm/px)
sig = 1.4826 * np.median(np.abs(dev - np.median(dev)))
dev = dev / sig
N = dev.shape[0]
for thdeg in (res['axes_angle_deg'],):
    for mirror in (False,):
        pts = []
        for p in ps:
            w = np.array([p['x_nm'] - ox - cx, p['y_nm'] - oy - cy])
            if abs(w[0]) > 3100 or abs(w[1]) > 3100 or p['equivalent_diameter_nm'] < 15:
                continue
            v = M @ w / (2 * px)
            pts.append(v)
        pts = np.array(pts)
        # kernel image of the points relative to origin 0 -> correlate with dev
        K = 1700
        ker = np.zeros((2 * K + 1, 2 * K + 1))
        for v in pts:
            r, c = int(round(v[0])) + K, int(round(v[1])) + K
            if 0 <= r < 2 * K + 1 and 0 <= c < 2 * K + 1:
                ker[r, c] += 1
        ker = ndi.gaussian_filter(ker, 1.0)
        # score(cb) = sum_i dev[cb + v_i]  = correlate(dev, ker) at cb
        cc = fftconvolve(dev, ker[::-1, ::-1], mode='same')
        pk = np.unravel_index(np.argmax(cc), cc.shape)
        cb = np.array(pk) * 2.0
        print('seed', seed, 'npts', len(pts), 'best cb (full px)', cb, 'score', cc[pk].round(1), 'median', np.median(cc).round(1), 'std', cc.std().round(1))
        print('frame centre 2047.5; offset from centre nm:', ((cb - 2047.5) * px).round(0), 'registered cb', res['register_shift_ref_px'])
        # second best
        cc2 = cc.copy(); r0, c0 = pk
        cc2[max(0, r0 - 30):r0 + 30, max(0, c0 - 30):c0 + 30] = -1e9
        pk2 = np.unravel_index(np.argmax(cc2), cc2.shape)
        print('second peak', cc2[pk2].round(1), 'at', np.array(pk2) * 2.0)
