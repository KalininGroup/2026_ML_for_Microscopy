"""Breakdown of the returned detections by the truth class behind them (development only)."""
import collections
import math
import pickle
import sys
import warnings

import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles')
warnings.filterwarnings('ignore')
import an_c

tag, seed = sys.argv[1], int(sys.argv[2])
lo, hi = float(sys.argv[3]), float(sys.argv[4])
rod = sys.argv[5] == 'rod'
res = pickle.load(open(an_c.LAB + '%s_seed%d.pkl' % (tag, seed), 'rb'))
o = res['out']
big, px = an_c.frames_of(res)
th = math.radians(o['axes_angle_deg'])
e1 = np.array([math.cos(th), math.sin(th)])
M = np.stack([e1, np.array([-e1[1], e1[0]])], axis=1)
scale = px / o['pixel_ref_nm']
cb = (np.array([511.5, 511.5]) + np.array(o['register_shift_ref_px'])) / scale
Minv = np.linalg.inv(M)
dets, sig = an_c.mod._detect_multi(big, px)
tr = res['truth']
T = np.array([(t['x'] - res['centre'][0], t['y'] - res['centre'][1]) for t in tr])
tree = cKDTree(T)
cnt = collections.Counter()
sizes = collections.defaultdict(list)
for d in dets:
    if d['border']:
        continue
    w = px * (Minv @ (np.array([d['row'], d['col']]) - cb))
    if abs(w[0]) > 3000 or abs(w[1]) > 3000:
        continue
    u = 0.75 * d['sm'] * px
    el = d['asp'] >= 2.0
    if rod:
        okc = el and d['deq'] + u >= lo and d['deq'] - u <= hi
    else:
        okc = (not el) and d['asp'] <= 2.0 and d['deq'] + u >= lo and d['deq'] - u <= hi
    if not okc:
        continue
    dist, j = tree.query(w, k=3)
    lab = 'none'
    for dd, jj in zip(dist, j):
        t = tr[jj]
        if dd <= 0.5 * t['deq'] + 5:
            a = t['L'] / t['d'] if t['L'] else 1.0
            want = lo <= t['deq'] <= hi and ((a >= 3) if rod else (a <= 1.6))
            lab = '%s %s' % (t['pop'], 'WANTED' if want else 'unwanted')
            sizes[lab].append((d['deq'], t['deq']))
            break
    cnt[lab] += 1
for k, v in sorted(cnt.items()):
    s = np.array(sizes[k]) if sizes[k] else None
    extra = '' if s is None else ' est/true deq median %.2f IQR %.2f-%.2f' % (np.median(s[:, 0] / s[:, 1]), *np.percentile(s[:, 0] / s[:, 1], [25, 75]))
    print('%-28s %4d%s' % (k, v, extra))
