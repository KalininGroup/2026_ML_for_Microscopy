import pickle, math, importlib.util, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SKILL = "results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
px = 2.93603396
seed = int(sys.argv[1])
wrong = [int(v) for v in sys.argv[2:]]
t = np.load(LAB + 'e3_seed%d_tiles.npz' % seed)['tiles'].astype(float)
info = pickle.load(open(LAB + 'e3_seed%d_info.pkl' % seed, 'rb'))
seq = list(t)
mod._grab = lambda m, n=None, tt=None: (seq.pop(0), px)
tiles, C, px_, M, n, ainfo = mod._acquire(None, lambda dx, dy: None, {})
cx, cy = info['truth']['centre_nm']
bx = np.array([p['x'] - cx for p in info['particles'] if p['deq'] > 20]); by = np.array([p['y'] - cy for p in info['particles'] if p['deq'] > 20])
tp = (M @ np.stack([bx, by])) / px            # (2, N) mosaic offsets of truth, px
ctr = (n - 1) / 2
R = 1700
T = np.zeros((2 * R + 1, 2 * R + 1))
for r, c in zip(tp[0], tp[1]):
    ri, ci = int(round(r)) + R, int(round(c)) + R
    if 0 <= ri <= 2 * R and 0 <= ci <= 2 * R:
        T[ri, ci] += 1
T = ndi.gaussian_filter(T, 2.0) * (2 * math.pi * 4.0)   # ~1 at a particle centre
print('seed', seed, 'registered C', [[round(float(v), 1) for v in c] for c in C])
for k in range(len(tiles)):
    dets, sg = mod._detect(tiles[k])
    pts = [[d['row'] - ctr, d['col'] - ctr] for d in dets if (not d['border']) and d['depth'] > 8 * sg]
    S = 560
    D = np.zeros((2 * S + 1, 2 * S + 1))
    for r, c in pts:
        D[int(round(r)) + S, int(round(c)) + S] += 1
    cc = fftconvolve(T, D[::-1, ::-1], mode='valid')       # shape (2*(R-S)+1)
    pk = np.unravel_index(int(np.argmax(cc)), cc.shape)
    Cb = np.array([pk[0] - (R - S), pk[1] - (R - S)], dtype=float)
    print('tile', k, 'registered C', np.round(C[k], 1), 'truth-best C', Cb, 'hits %.0f of %d' % (cc.max(), len(pts)), 'diff', np.round(Cb - C[k], 1))
