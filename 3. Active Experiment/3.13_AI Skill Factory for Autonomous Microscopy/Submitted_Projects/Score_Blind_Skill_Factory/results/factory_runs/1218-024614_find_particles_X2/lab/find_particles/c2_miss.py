"""Why do wanted particles have no candidate? shape / size / neighbour analysis on dumped detections."""
import sys
import numpy as np
sys.path.insert(0, 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles')
from b1_eval import DATA

rows = []
for seed, D in DATA.items():
    det, tr = D['det'], D['truth']
    x0, y0 = D['x0y0']
    allxy = np.array([[q['x'], q['y']] for q in tr])
    for q in tr:
        if abs(q['x'] - x0 * 1e9) > 3000 or abs(q['y'] - y0 * 1e9) > 3000:
            continue
        d2 = np.hypot(det[:, 0] - q['x'], det[:, 1] - q['y'])
        k = int(np.argmin(d2))
        # nearest other true particle
        dt = np.hypot(allxy[:, 0] - q['x'], allxy[:, 1] - q['y'])
        dt = np.sort(dt)[1]
        rows.append((q['d'], q['a'], str(q['shape']), d2[k], dt, 0.5 * q['d'] + 5, det[k, 2], det[k, 12]))
shapes = sorted(set(r[2] for r in rows))
print('shapes', shapes)
for sh in shapes:
    R = [r for r in rows if r[2] == sh]
    print(sh, 'n', len(R), 'd median %.0f' % np.median([r[0] for r in R]))
    for lo, hi in ((0, 10), (10, 20), (20, 30), (30, 45), (45, 70), (70, 400)):
        S = [r for r in R if lo <= r[0] < hi]
        if not S:
            continue
        hit = np.mean([r[3] <= r[5] for r in S])
        far = np.mean([r[3] > 3 * r[5] for r in S])
        near_nb = np.mean([r[4] < 1.2 * (r[0] + 10) for r in S])
        miss = [r for r in S if r[3] > r[5]]
        nb_miss = np.mean([r[4] < 1.2 * (r[0] + 10) for r in miss]) if miss else 0
        print('  d %3d-%3d n %4d hit %.2f far(>3 tol) %.2f | touching-nb frac all %.2f among misses %.2f | miss mean dark %.1f' %
              (lo, hi, len(S), hit, far, near_nb, nb_miss, np.mean([r[7] for r in miss]) if miss else 0))
