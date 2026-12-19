"""Which truth population is behind the selected detections of the ref tile (development only)."""
import collections
import importlib.util
import math
import pickle
import sys
import warnings

import numpy as np
from scipy.spatial import cKDTree

warnings.filterwarnings('ignore')
LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk', sys.argv[1])
sk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sk)
r = pickle.load(open(LAB + sys.argv[2] + '.pkl', 'rb'))
size = r['params']['size_nm']
asp = r['params']['aspect']
im = r['imgs'][0]
a = im['img'].astype(float)
px = im['px']
th = math.radians(r['out']['axes_angle_deg'])
e1 = np.array([math.cos(th), math.sin(th)])
M = np.stack([e1, np.array([-e1[1], e1[0]])], axis=1)
Minv = np.linalg.inv(M)
c = (a.shape[0] - 1) / 2.0
T = np.array([(t['x'] - r['centre'][0], t['y'] - r['centre'][1]) for t in r['truth']])
tr = r['truth']
tree = cKDTree(T)
dets = [d for d in sk._detect_tile(a, px) if not d['border']]
sel = sk._select(dets, size, asp, px)
print(r['params'], 'dets', len(dets), 'selected', len(sel))
cnt = collections.Counter()
ex = collections.defaultdict(list)
for d in sel:
    w = px * (Minv @ (np.array([d['row'], d['col']]) - c))
    if abs(w[0]) > 1300 or abs(w[1]) > 1300:
        continue
    dist, j = tree.query(w)
    t = tr[j]
    a_t = t['L'] / t['d'] if t['L'] else 1.0
    lab = 'none' if dist > 0.5 * t['deq'] + 5 else '%s %s' % (t['pop'], 'WANTED' if (size[0] <= t['deq'] <= size[1] and asp[0] <= a_t <= asp[1]) else 'unwanted')
    cnt[lab] += 1
    if lab != 'none':
        ex[lab].append((d['deq'], d['asp'], t['deq'], a_t))
for k, v in sorted(cnt.items()):
    e = np.array(ex[k]) if ex[k] else None
    s = '' if e is None else ' est deq med %.1f asp med %.1f | true deq med %.1f asp med %.1f' % (np.median(e[:, 0]), np.median(e[:, 1]), np.median(e[:, 2]), np.median(e[:, 3]))
    print('%-24s %3d%s' % (k, v, s))
# for wanted truth within region: what did detection give?
miss = collections.Counter()
dxy = np.array([px * (Minv @ (np.array([d['row'], d['col']]) - c)) for d in dets])
dtree = cKDTree(dxy)
meas = []
for i, t in enumerate(tr):
    a_t = t['L'] / t['d'] if t['L'] else 1.0
    if size[0] <= t['deq'] <= size[1] and asp[0] <= a_t <= asp[1] and abs(T[i, 0]) < 1300 and abs(T[i, 1]) < 1300:
        dist, j = dtree.query(T[i])
        if dist <= 0.5 * t['deq'] + 5:
            meas.append((t['deq'], a_t, dets[j]['deq'], dets[j]['asp']))
            miss['detected'] += 1
        else:
            miss['not detected'] += 1
print('wanted truth in region:', dict(miss))
if meas:
    m = np.array(meas)
    print('wanted detected: true deq med %.1f, est deq med %.1f (IQR %.1f-%.1f); est asp med %.1f (IQR %.1f-%.1f)' % (
        np.median(m[:, 0]), np.median(m[:, 2]), *np.percentile(m[:, 2], [25, 75]), np.median(m[:, 3]), *np.percentile(m[:, 3], [25, 75])))
