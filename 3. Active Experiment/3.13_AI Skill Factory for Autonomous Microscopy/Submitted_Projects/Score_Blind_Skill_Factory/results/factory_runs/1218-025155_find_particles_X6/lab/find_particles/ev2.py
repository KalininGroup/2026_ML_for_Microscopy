import pickle, math, importlib.util, sys
import numpy as np
from scipy import ndimage as ndi

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
spec = importlib.util.spec_from_file_location("skill_try", "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
px = 2.936
TH = math.radians(6.3)
M = np.array([[math.cos(TH), -math.sin(TH)], [math.sin(TH), math.cos(TH)]])
d = pickle.load(open(LAB + 'e2_seed354.pkl', 'rb'))
r0 = d['recs'][0]
cx, cy = r0['last']['centre_nm']
a = r0['img'].astype(float)
n = a.shape[0]
ctr = (n - 1) / 2
parts = [dict(x=p['x_nm'], y=p['y_nm'], deq=p['equivalent_diameter_nm'], asp=(p['size_nm']['L'] / p['size_nm']['d'] if 'L' in p['size_nm'] else 1.0), shape=p['shape'], pop=p['population'])
         for p in r0['last']['objects']['particles']]
f = a / mod._bg(a)
for sm in (1.5, 3.0):
    dev = 1 - ndi.gaussian_filter(f, sm)
    sig = 1.4826 * np.median(np.abs(dev - np.median(dev)))
    print('smooth', sm, 'sigma', sig)
    for shape in ('cube', 'sphere', 'rod'):
        for lo, hi in ((10, 20), (20, 40), (40, 80)):
            snr = []
            for p in parts:
                if p['shape'] != shape or not (lo <= p['deq'] < hi):
                    continue
                q = M @ np.array([p['x'] - cx, p['y'] - cy]) / px + ctr
                r, c = int(round(q[0])), int(round(q[1]))
                if 30 <= r < n - 30 and 30 <= c < n - 30:
                    w = dev[r - 5:r + 6, c - 5:c + 6]
                    snr.append(w.max() / sig)
            if snr:
                print('  %6s deq %2d-%2d n %3d peak SNR pct10/50/90: %s' % (shape, lo, hi, len(snr), np.round(np.percentile(snr, [10, 50, 90]), 1)))
# random baseline
dev = 1 - ndi.gaussian_filter(f, 1.5)
sig = 1.4826 * np.median(np.abs(dev - np.median(dev)))
rng = np.random.default_rng(0)
base = []
for _ in range(2000):
    r, c = rng.integers(30, n - 30, 2)
    base.append(dev[r - 5:r + 6, c - 5:c + 6].max() / sig)
print('random 11x11 window peak SNR pct10/50/90', np.round(np.percentile(base, [10, 50, 90]), 1))
