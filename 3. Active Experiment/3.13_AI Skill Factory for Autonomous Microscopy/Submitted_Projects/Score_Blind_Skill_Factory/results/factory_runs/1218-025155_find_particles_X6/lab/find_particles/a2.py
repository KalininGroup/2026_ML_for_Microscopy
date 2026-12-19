import pickle, math
import numpy as np
from scipy import ndimage as ndi

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
d = pickle.load(open(LAB + 'e2_seed354.pkl', 'rb'))
r0 = d['recs'][0]
last = r0['last']
print({k: (v if k != 'objects' else '...') for k, v in last.items()})
objs = last['objects']
print(objs.keys())
ps = objs['particles']
print(len(ps), ps[0].keys())
for k, v in objs.items():
    if k != 'particles':
        print(k, str(v)[:200])
a = r0['img'].astype(float)
n = a.shape[0]
px = r0['pxm']
cx, cy = last['centre_nm']
f = a / ndi.gaussian_filter(a, 40)
s = ndi.gaussian_filter(f, 1.5)
dev = 1 - s
print('dev std', dev.std())
rows = []
for swap in (0, 1):
    for sx in (1, -1):
        for sy in (1, -1):
            vals = []
            for p in ps:
                dx, dy = p['x_nm'] - cx, p['y_nm'] - cy
                if swap:
                    dx, dy = dy, dx
                r = sx * dx / px + (n - 1) / 2
                c = sy * dy / px + (n - 1) / 2
                if 20 <= r < n - 20 and 20 <= c < n - 20 and p['equivalent_diameter_nm'] > 25:
                    vals.append(dev[int(round(r)) - 2:int(round(r)) + 3, int(round(c)) - 2:int(round(c)) + 3].mean())
            print(swap, sx, sy, 'n', len(vals), 'mean dev at particles', round(float(np.mean(vals)), 4), 'median', round(float(np.median(vals)), 4))
