"""Does the scale of the maximum scale-normalised LoG response at a particle give its size? (tile of seed 291 from l4_dose_291.pkl)"""
import sys, math, pickle, collections
import numpy as np
from scipy import ndimage as ndi
LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
seed = int(sys.argv[1])
d = pickle.load(open(LAB + 'l4_dose_%d.pkl' % seed, 'rb'))
d0 = pickle.load(open(LAB + 'l3_seed%d.pkl' % seed, 'rb'))
th = math.radians(d0['res']['axes_angle_deg'])
M = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
ox, oy = d['truth']['offset_nm']; cx, cy = d['truth']['centre_nm']
ps = d['ps']; par = d['params']
n = 2048
a, px, t = d['out'][n]
a = a.astype(float)


def bg(a, b=16, size=15):
    n0, n1 = a.shape
    s = a[:n0 // b * b, :n1 // b * b].reshape(n0 // b, b, n1 // b, b).mean((1, 3))
    z = ndi.zoom(ndi.median_filter(s, size=size, mode='nearest'), b, order=1)
    return np.pad(z, ((0, n0 - z.shape[0]), (0, n1 - z.shape[1])), mode='edge')


dev = 1.0 - a / bg(a)
print('px', px)
dd = np.geomspace(8.0, 140.0, 14)                  # candidate diameters (nm)
sig = dd / (2 * math.sqrt(2) * px)                 # sigma in px
R = []
for s in sig:
    b = max(1, int(s / 3.0))
    if b > 1:
        n2 = n // b * b
        small = dev[:n2, :n2].reshape(n2 // b, b, n2 // b, b).mean((1, 3))
        r = -(s / b) ** 2 * ndi.gaussian_laplace(small, s / b)
        r = ndi.zoom(r, b, order=1)
        r = np.pad(r, ((0, n - r.shape[0]), (0, n - r.shape[1])), mode='edge')
    else:
        r = -s * s * ndi.gaussian_laplace(dev, s)
    R.append(r)
R = np.array(R)
noise = np.array([1.4826 * np.median(np.abs(r[::4, ::4] - np.median(r[::4, ::4]))) for r in R])
print('noise per scale', noise.round(5))
rows = []
for p in ps:
    w = np.array([p['x_nm'] - ox - cx, p['y_nm'] - oy - cy])
    pix = (n - 1) / 2.0 + M @ w / px
    r, c = int(round(pix[0])), int(round(pix[1]))
    if not (80 < r < n - 80 and 80 < c < n - 80):
        continue
    z = R[:, r - 3:r + 4, c - 3:c + 4].reshape(len(sig), -1).max(1) / noise
    k = int(np.argmax(z))
    rows.append((p['population'], p['equivalent_diameter_nm'], dd[k], z[k]))
for pop in ('MgO cube', 'Au sphere', 'ZnO rod'):
    v = np.array([(r[1], r[2], r[3]) for r in rows if r[0] == pop])
    if len(v) < 5:
        continue
    print(pop, len(v), 'corr(true, est) %.2f' % np.corrcoef(v[:, 0], v[:, 1])[0, 1], 'median est/true %.2f' % np.median(v[:, 1] / v[:, 0]))
    for lo, hi in ((0, 10), (10, 16), (16, 22), (22, 30), (30, 40), (40, 60), (60, 200)):
        s = v[(v[:, 0] >= lo) & (v[:, 0] < hi)]
        if len(s):
            print('   true %3d-%3d n %3d est p10/50/90 %.0f/%.0f/%.0f   z med %.1f  frac z>4: %.2f' % (lo, hi, len(s), *np.percentile(s[:, 1], [10, 50, 90]), np.median(s[:, 2]), (s[:, 2] > 4).mean()))
