"""Offline prototype: detect + size on the saved start-view tile, grade by population (development only)."""
import math
import pickle
import sys
import warnings

import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage import filters, measure, morphology, segmentation

warnings.filterwarnings('ignore')
LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
import importlib.util
spec = importlib.util.spec_from_file_location('sk', sys.argv[1])
sk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sk)

if len(sys.argv) > 3:
    cs, cf, ck1, ck2 = [float(v) for v in sys.argv[3:7]]
    _orig = sk._detect_scale
    def _dt(a, px):
        dc = _orig(a, px, cs, cf, ck1, ck2)
        df = _orig(a, px, 1.0, 0.50, 3.0, 5.0)
        out = list(dc)
        cc = np.array([[d['row'], d['col'], 0.5 * d['deq'] / px + 3.0] for d in dc]) if dc else None
        for d in df:
            if d['deq'] > 30.0 or d['asp'] >= 2.0:
                continue
            if dc and bool(np.any(np.hypot(cc[:, 0] - d['row'], cc[:, 1] - d['col']) < cc[:, 2])):
                continue
            out.append(d)
        return out
    sk._detect_tile = _dt
r = pickle.load(open(LAB + 't2_e1_seed2.pkl', 'rb'))
which = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
im = [i for i in r['imgs'] if i['n'] == which][0]
a = im['img'].astype(float)
px = im['px']
th = math.radians(6.23)
e1 = np.array([math.cos(th), math.sin(th)])
M = np.stack([e1, np.array([-e1[1], e1[0]])], axis=1)
Minv = np.linalg.inv(M)
T = np.array([(t['x'] - r['centre'][0], t['y'] - r['centre'][1]) for t in r['truth']])
c = (a.shape[0] - 1) / 2.0
dets = sk._detect_tile(a, px)
print('n det', len(dets), 'px', px)
W = []
for d in dets:
    if d['border']:
        continue
    w = px * (Minv @ (np.array([d['row'], d['col']]) - c))
    W.append((w, d))
tree = cKDTree(T)
inside = np.hypot(*(T.T)) < 1e9
R = 1300.0
tr = r['truth']
# recall per population over the interior of the tile
cnt = {}
for w, d in W:
    pass
Wxy = np.array([w for w, d in W])
dt = cKDTree(Wxy)
for pop in ('MgO cube', 'Au sphere', 'ZnO rod'):
    idx = [i for i, t in enumerate(tr) if t['pop'] == pop and abs(T[i, 0]) < R and abs(T[i, 1]) < R]
    hit, ratio = 0, []
    for i in idx:
        dist, j = dt.query(T[i])
        if dist <= 0.5 * tr[i]['deq'] + 5:
            hit += 1
            ratio.append(W[j][1]['deq'] / tr[i]['deq'])
    print(pop, 'n', len(idx), 'detected %d (%.2f)' % (hit, hit / max(len(idx), 1)), 'deq est/true median %.2f IQR %.2f-%.2f' % ((np.median(ratio), *np.percentile(ratio, [25, 75])) if ratio else (0, 0, 0)))
# false detections: not within tolerance of any truth
nf = 0
nin = 0
for w, d in W:
    if abs(w[0]) < R and abs(w[1]) < R:
        nin += 1
        dist, j = tree.query(w)
        if dist > 0.5 * tr[j]['deq'] + 5:
            nf += 1
print('detections inside', nin, 'false', nf)
# six classes F1 inside the interior
REQ = [((lo, 3 * lo), asp) for lo in (10, 20, 40) for asp in ((1.0, 1.6), (3.0, 50.0))]
for size, asp in REQ:
    sel = [i for i, t in enumerate(tr) if size[0] <= t['deq'] <= size[1] and asp[0] <= ((t['L'] / t['d']) if t['L'] else 1.0) <= asp[1]
           and abs(T[i, 0]) < R and abs(T[i, 1]) < R]
    out = sk._select(dets, size, asp, px)
    pos = []
    for d in out:
        w = px * (Minv @ (np.array([d['row'], d['col']]) - c))
        if abs(w[0]) < R and abs(w[1]) < R:
            pos.append(w)
    used, tp = set(), 0
    for w in pos:
        for i in sel:
            if i not in used and math.hypot(T[i, 0] - w[0], T[i, 1] - w[1]) <= 0.5 * tr[i]['deq'] + 5:
                used.add(i)
                tp += 1
                break
    prec = tp / len(pos) if pos else 0
    rec = tp / len(sel) if sel else 1
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0
    print('%-8s %-10s true %3d found %3d tp %3d prec %.2f rec %.2f F1 %.2f' % (size, asp, len(sel), len(pos), tp, prec, rec, f1))
