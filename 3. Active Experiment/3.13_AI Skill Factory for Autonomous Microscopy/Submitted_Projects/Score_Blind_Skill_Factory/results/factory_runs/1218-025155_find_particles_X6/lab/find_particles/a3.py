import pickle, math
import numpy as np
from scipy import ndimage as ndi

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
d = pickle.load(open(LAB + 'e2_seed354.pkl', 'rb'))
r0 = d['recs'][0]
last = r0['last']
ps = last['objects']['particles']
a = r0['img'].astype(float)
n = a.shape[0]
px = r0['pxm']
cx, cy = last['centre_nm']
f = a / ndi.gaussian_filter(a, 40)
dev = 1 - ndi.gaussian_filter(f, 1.5)
big = [p for p in ps if p['equivalent_diameter_nm'] > 30 and math.hypot(p['x_nm'] - cx, p['y_nm'] - cy) < 1300]
print('n big', len(big))
res = []
for mir in (1, -1):
    for th in np.arange(0, 360, 1.0):
        c, s = math.cos(math.radians(th)), math.sin(math.radians(th))
        vals = []
        for p in big:
            dx, dy = p['x_nm'] - cx, p['y_nm'] - cy
            u = c * dx - s * dy
            v = (s * dx + c * dy) * mir
            r = u / px + (n - 1) / 2
            q = v / px + (n - 1) / 2
            ri, qi = int(round(r)), int(round(q))
            if 3 <= ri < n - 3 and 3 <= qi < n - 3:
                vals.append(dev[ri - 2:ri + 3, qi - 2:qi + 3].mean())
        res.append((float(np.mean(vals)), mir, th))
res.sort(reverse=True)
print(res[:8])
print('median score', np.median([r[0] for r in res]))
