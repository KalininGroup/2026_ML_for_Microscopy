import pickle, math, itertools
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
px = 2.936
for seed in (12, 1, 22):
    t = np.load(LAB + 'seed%d_tiles.npz' % seed)['tiles'].astype(float)
    info = pickle.load(open(LAB + 'seed%d_info.pkl' % seed, 'rb'))
    cx, cy = info['truth']['centre_nm']
    a = t[0]
    n = a.shape[0]
    f = a / ndi.gaussian_filter(a, 40)
    s = ndi.gaussian_filter(f, 1.5)
    dev = 1 - s
    dev = dev - dev.mean()
    best = None
    N = 3 * n
    for swap in (0, 1):
        for sx in (1, -1):
            for sy in (1, -1):
                img = np.zeros((N, N))
                for p in info['particles']:
                    dx, dy = p['x'] - cx, p['y'] - cy
                    if swap:
                        dx, dy = dy, dx
                    r = sx * dx / px + N / 2
                    c = sy * dy / px + N / 2
                    if 0 <= r < N and 0 <= c < N and p['deq'] > 30:
                        img[int(r), int(c)] += 1
                # cross-correlate: dev (n x n) against img shifted
                m = ndi.gaussian_filter(img, 3)
                cc = fftconvolve(m, dev[::-1, ::-1], mode='valid')   # (N-n+1)^2
                k = np.unravel_index(int(np.argmax(cc)), cc.shape)
                z = (cc.max() - cc.mean()) / cc.std()
                print(seed, swap, sx, sy, 'peak at', k, 'shift from centre', (k[0] - n, k[1] - n), 'z', round(z, 1))
                if best is None or z > best[0]:
                    best = (z, swap, sx, sy, k)
    print('best', seed, best)
