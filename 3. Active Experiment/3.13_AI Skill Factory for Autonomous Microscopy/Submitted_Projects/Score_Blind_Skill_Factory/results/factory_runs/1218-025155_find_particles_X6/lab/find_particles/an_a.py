"""Offline: run try3's detector on the saved big frames and compare with the truth (development only)."""
import importlib.util
import math
import pickle
import sys
import warnings

import numpy as np
from scipy.spatial import cKDTree

warnings.filterwarnings('ignore')
LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
SK = 'results/factory_runs/1218-025155_find_particles_X6/loop1/find_particles/try3/skill.py'
spec = importlib.util.spec_from_file_location('t3', SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def geometry(res):
    o = res['out']
    big = [r for r in res['imgs'] if r['n'] == 4096][0]
    px = big['px']
    ref = [r for r in res['imgs'] if r['n'] == 1024][0]
    pxr = ref['px']
    th = math.radians(o['axes_angle_deg'])
    e1 = np.array([math.cos(th), math.sin(th)])
    p = np.array([-e1[1], e1[0]])
    M = np.stack([e1, p], axis=1)
    scale = px / pxr
    d = np.array(o['register_shift_ref_px'])
    cb = (np.array([511.5, 511.5]) + d) / scale
    return big['img'].astype(float), px, M, cb


def analyse(seed, show=True):
    res = pickle.load(open(LAB + 'A_seed%d.pkl' % seed, 'rb'))
    big, px, M, cb = geometry(res)
    tr = res['truth']
    Minv = np.linalg.inv(M)
    dets, sig = mod._detect_multi(big, px)
    rows = []
    for d in dets:
        w = px * (Minv @ (np.array([d['row'], d['col']]) - cb))
        rows.append((w[0], w[1], d['deq'], d['asp'], d['border']))
    rows = np.array(rows)
    T = np.array([(t['x'] - res['centre'][0], t['y'] - res['centre'][1]) for t in tr])   # relative to the start centre
    tree = cKDTree(T)
    return res, rows, tr, T, tree


if __name__ == '__main__':
    for seed in [int(s) for s in sys.argv[1:]]:
        res, rows, tr, T, tree = analyse(seed)
        print('seed', seed, res['params'], 'n det', len(rows))
        win = (np.abs(T[:, 0]) <= 3000) & (np.abs(T[:, 1]) <= 3000)
        print(' truth in window', win.sum())
        # match detections to nearest truth particle within tolerance 0.5 deq + 5
        for pop in ('MgO cube', 'Au sphere', 'ZnO rod'):
            idx = [i for i, t in enumerate(tr) if t['pop'] == pop and win[i]]
            print(' ', pop, len(idx))
        dist, j = tree.query(rows[:, :2])
        for pop in ('MgO cube', 'Au sphere', 'ZnO rod'):
            sel = [k for k in range(len(rows)) if tr[j[k]]['pop'] == pop and dist[k] <= 0.5 * tr[j[k]]['deq'] + 5
                   and abs(rows[k, 0]) < 3000 and abs(rows[k, 1]) < 3000]
            if not sel:
                continue
            td = np.array([tr[j[k]]['deq'] for k in sel])
            md = rows[sel, 2]
            ma = rows[sel, 3]
            print('  %-10s matched dets %4d  est/true deq: median %.2f  IQR %.2f..%.2f ; asp est median %.2f IQR %.2f..%.2f'
                  % (pop, len(sel), np.median(md / td), *np.percentile(md / td, [25, 75]), np.median(ma), *np.percentile(ma, [25, 75])))
        # recall per truth particle: is there any detection within tolerance
        dt = cKDTree(rows[:, :2])
        for pop in ('MgO cube', 'Au sphere', 'ZnO rod'):
            idx = [i for i, t in enumerate(tr) if t['pop'] == pop and win[i]]
            dd = np.array([dt.query(T[i])[0] for i in idx])
            tol = np.array([0.5 * tr[i]['deq'] + 5 for i in idx])
            hit = dd <= tol
            deqs = np.array([tr[i]['deq'] for i in idx])
            bins = [0, 10, 15, 20, 25, 30, 40, 50, 200]
            s = []
            for a, b in zip(bins[:-1], bins[1:]):
                k = (deqs >= a) & (deqs < b)
                if k.sum() > 0:
                    s.append('%d-%d: %d/%d' % (a, b, hit[k].sum(), k.sum()))
            print('  recall of any detection', pop, ' '.join(s))
