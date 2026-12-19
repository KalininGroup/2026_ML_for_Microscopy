"""Offline: where are the no-detection particles? (development only)"""
import sys, pickle, math, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
for seed in (273, 189):
    D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); tr = D['truth']
    tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
    x0, y0 = D['x0y0']
    res = mod._analyse(tiles, D['px'], 1024, x0, y0, [0, 1e9], [0, 1e9], True)
    dets = np.array([[d[0], d[1], d[2], d[3]] for d in res['detections']])
    P = [p for p in tr if abs(p['x'] - x0 * 1e9) < 3000 and abs(p['y'] - y0 * 1e9) < 3000 and 15 <= p['d'] <= 60]
    xy = np.array([[p['x'], p['y']] for p in tr])
    rows = []
    for p in P:
        dd = np.hypot(dets[:, 0] - p['x'], dets[:, 1] - p['y'])
        det = (dd <= 0.5 * p['d'] + 5).any()
        dn = np.hypot(xy[:, 0] - p['x'], xy[:, 1] - p['y']); dn[dn == 0] = 1e9
        # any detection anywhere near (within 100 nm)?
        near = (dd <= 100).any()
        rows.append((p['x'] - x0 * 1e9, p['y'] - y0 * 1e9, p['d'], dn.min(), det, near, p['shape']))
    R = rows
    nd = np.array([not r[4] for r in R]); nn = np.array([r[3] for r in R]); near = np.array([r[5] for r in R])
    print('seed', seed, 'n', len(R), 'no-det frac', nd.mean(), ' of those, a detection within 100 nm exists:', near[nd].mean())
    for a, b in ((0, 30), (30, 60), (60, 100), (100, 200), (200, 1e9)):
        s = (nn >= a) & (nn < b)
        print('  nearest true neighbour in [%g,%g): n %d no-det %.2f' % (a, b, s.sum(), nd[s].mean() if s.any() else 0))
    X = np.array([r[0] for r in R]); Y = np.array([r[1] for r in R])
    for name, v in (('x', X), ('y', Y)):
        for a, b in ((-3000, -2000), (-2000, -1000), (-1000, 0), (0, 1000), (1000, 2000), (2000, 3000)):
            s = (v >= a) & (v < b)
            print('  %s in [%d,%d): n %d no-det %.2f' % (name, a, b, s.sum(), nd[s].mean() if s.any() else 0))
    # density of detections around each missed particle vs hit particle (local clutter)
    # local density of true particles within 300 nm
    dens = []
    for r in R:
        dn = np.hypot(xy[:, 0] - (r[0] + x0 * 1e9), xy[:, 1] - (r[1] + y0 * 1e9))
        dens.append((dn < 300).sum() - 1)
    dens = np.array(dens)
    for a, b in ((0, 3), (3, 6), (6, 10), (10, 100)):
        s = (dens >= a) & (dens < b)
        print('  true neighbours within 300 nm in [%d,%d): n %d no-det %.2f' % (a, b, s.sum(), nd[s].mean() if s.any() else 0))
