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


def bg(a, b=8, size=15):
    n0, n1 = a.shape
    s = a[:n0 // b * b, :n1 // b * b].reshape(n0 // b, b, n1 // b, b).mean((1, 3))
    z = ndi.zoom(ndi.median_filter(s, size=size, mode='nearest'), b, order=1)
    return np.pad(z, ((0, n0 - z.shape[0]), (0, n1 - z.shape[1])), mode='edge')


def wanted(p):
    a = p['size_nm']['L'] / p['size_nm']['d'] if 'L' in p['size_nm'] else 1.0
    return par['size_nm'][0] <= p['equivalent_diameter_nm'] <= par['size_nm'][1] and par['aspect'][0] <= a <= par['aspect'][1]


for n in (1024, 2048):
    a, px, t = d['out'][n]
    a = a.astype(float)
    f = a / bg(a, max(2, n // 256), 15)
    for sm in (1.0, 2.0, 4.0, 8.0):
        s = sm * 1024 / n * 2.0 / 2.0
        dev = 1.0 - ndi.gaussian_filter(f, s)
        sig = 1.4826 * np.median(np.abs(dev[::2, ::2] - np.median(dev[::2, ::2])))
        zs = []
        for p in ps:
            w = np.array([p['x_nm'] - ox - cx, p['y_nm'] - oy - cy])
            pix = (n - 1) / 2.0 + M @ w / px
            r, c = int(round(pix[0])), int(round(pix[1]))
            if not (20 < r < n - 20 and 20 < c < n - 20):
                continue
            rad = max(1.0, 0.5 * p['equivalent_diameter_nm'] / px)
            h = int(max(1, min(rad * 0.6, 15)))
            v = dev[r - h:r + h + 1, c - h:c + h + 1]
            zs.append((p['population'], wanted(p), v.mean() / sig))
        zw = np.array([z for pop, w_, z in zs if w_])
        zc = np.array([z for pop, w_, z in zs if pop == 'MgO cube'])
        print('n', n, 'px %.2f' % px, 'sm_px %.1f' % s, 'sigma %.5f' % sig, '| wanted', len(zw), 'median z %.2f' % np.median(zw),
              'frac>3 %.2f' % (zw > 3).mean(), 'p25/50/75', np.percentile(zw, [25, 50, 75]).round(1),
              '| all cubes', len(zc), 'frac>3 %.2f' % (zc > 3).mean(), 'median %.2f' % np.median(zc))
