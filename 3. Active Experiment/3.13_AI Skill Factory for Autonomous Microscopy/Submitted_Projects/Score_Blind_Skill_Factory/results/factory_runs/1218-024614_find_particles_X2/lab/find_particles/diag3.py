"""Relate measured mask dimensions (dA, L, W) to the true size per shape, on stored tiles (diagnosis only)."""
import sys, pickle, math, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
rows = []
for seed in (273, 189):
    D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); tr = D['truth']
    tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
    x0, y0 = D['x0y0']
    res = mod._analyse(tiles, D['px'], 1024, x0, y0, (0, 1e9), (0, 1e9), True)
    T = np.array([[t['x'], t['y']] for t in tr])
    for d in res['detections']:
        dist = np.hypot(T[:, 0] - d[0], T[:, 1] - d[1])
        i = int(np.argmin(dist)); t = tr[i]
        if dist[i] <= 0.5 * t['d'] + 5:
            sz = t['size']
            rows.append((t['shape'], t['d'], sz.get('a', sz.get('d', 0)), sz.get('L', 0), d[5], d[6], d[7], d[8], d[3], d[2], seed))
import collections
by = collections.defaultdict(list)
for r in rows:
    by[r[0]].append(r)
for sh, rr in by.items():
    rr = np.array([r[1:] for r in rr], dtype=float)
    print(sh, len(rr))
    d_true, s1, L_true, dA, L, W, dark, asp, eqd = rr[:, 0], rr[:, 1], rr[:, 2], rr[:, 3], rr[:, 4], rr[:, 5], rr[:, 6], rr[:, 7], rr[:, 8]
    if sh == 'rod':
        # width s1 = d (rod diameter), length L_true
        for lo, hi in ((5, 10), (10, 15), (15, 20), (20, 30), (30, 60)):
            k = (s1 >= lo) & (s1 < hi)
            if k.sum() > 3:
                print('  rod width %2d-%2d n=%3d  W mean %.1f (W-w %.1f)   Ltrue %.0f  L-Ltrue %.1f  dA %.1f' % (lo, hi, k.sum(), W[k].mean(), (W[k] - s1[k]).mean(), L_true[k].mean(), (L[k] - L_true[k]).mean(), dA[k].mean()))
    else:
        for lo, hi in ((5, 10), (10, 15), (15, 20), (20, 30), (30, 50), (50, 100)):
            k = (s1 >= lo) & (s1 < hi)
            if k.sum() > 3:
                print('  %s size %2d-%3d n=%3d  dA %.1f  dA-size %.1f  dA/dtrue %.2f  dark %.1f' % (sh, lo, hi, k.sum(), dA[k].mean(), (dA[k] - s1[k]).mean(), (dA[k] / d_true[k]).mean(), dark[k].mean()))
