"""For truth particles matched to a detection: relate mask dA, L, W, dark to true d, shape (cube / sphere / rod)."""
import pickle, math
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
rows = []
for seed in (273, 189):
    D = pickle.load(open(LAB + 'a5_det%d.pkl' % seed, 'rb'))
    det, tr = D['det'], D['truth']
    nt = 0
    for t in tr:
        if abs(t['x'] - D['x0y0'][0] * 1e9) > 3000 or abs(t['y'] - D['x0y0'][1] * 1e9) > 3000:
            continue
        nt += 1
        d2 = np.hypot(det[:, 0] - t['x'], det[:, 1] - t['y'])
        k = np.argmin(d2)
        tol = 0.5 * t['d'] + 5
        if d2[k] <= tol:
            e = det[k]
            rows.append((seed, t['shape'], t['d'], t['a'], d2[k], e[2], e[3], e[5], e[6], e[7], e[8]))
        else:
            rows.append((seed, t['shape'], t['d'], t['a'], -1, 0, 0, 0, 0, 0, 0))
    print(seed, 'truth in box', nt)
import collections
R = np.array([(r[0], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10]) for r in rows])
sh = np.array([r[1] for r in rows])
for s in ('cube', 'sphere', 'rod'):
    m = sh == s
    print(s, m.sum(), 'detected', (R[m, 3] >= 0).sum())
    edges = [0, 10, 20, 30, 40, 60, 90, 130, 400]
    for lo, hi in zip(edges[:-1], edges[1:]):
        mm = m & (R[:, 1] >= lo) & (R[:, 1] < hi)
        if mm.sum() == 0:
            continue
        dd = mm & (R[:, 3] >= 0)
        if dd.sum() == 0:
            print('  d %3d-%3d n %3d det 0' % (lo, hi, mm.sum())); continue
        q = R[dd]
        print('  d %3d-%3d n %3d det %3d | dA/d med %.2f | L med %.0f W med %.0f | dark med %.1f | est eqd/d %.2f | est asp med %.2f true a %.2f' % (
            lo, hi, mm.sum(), dd.sum(), np.median(q[:, 5] / q[:, 1]), np.median(q[:, 6]), np.median(q[:, 7]),
            np.median(q[:, 8]), np.median(q[:, 4] / q[:, 1]), np.median(q[:, 9] * 0 + q[:, 6] / np.maximum(q[:, 7], 1)), np.median(q[:, 2])))
