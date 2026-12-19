"""Systematic offset between detections and true particle centres (dx, dy), per seed, per shape, per size."""
import sys
import numpy as np
sys.path.insert(0, 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles')
from b1_eval import DATA

for seed, D in DATA.items():
    det, tr = D['det'], D['truth']
    x0, y0 = D['x0y0']
    dx, dy, dd, sh = [], [], [], []
    for q in tr:
        if abs(q['x'] - x0 * 1e9) > 3000 or abs(q['y'] - y0 * 1e9) > 3000 or q['d'] < 20:
            continue
        d2 = np.hypot(det[:, 0] - q['x'], det[:, 1] - q['y'])
        k = int(np.argmin(d2))
        if d2[k] < 40:
            dx.append(det[k, 0] - q['x']); dy.append(det[k, 1] - q['y']); dd.append(q['d']); sh.append(str(q['shape']))
    dx, dy, dd, sh = map(np.array, (dx, dy, dd, sh))
    print('seed', seed, 'n', len(dx), 'mean offset (%.2f, %.2f) nm, median (%.2f, %.2f), std (%.2f, %.2f), rms radial %.2f' %
          (dx.mean(), dy.mean(), np.median(dx), np.median(dy), dx.std(), dy.std(), np.sqrt((dx ** 2 + dy ** 2).mean())))
    for s in ('cube', 'rod', 'sphere'):
        m = sh == s
        if m.sum() > 5:
            print('   ', s, m.sum(), 'median (%.2f, %.2f) std (%.2f, %.2f)' % (np.median(dx[m]), np.median(dy[m]), dx[m].std(), dy[m].std()))
    # distance quantiles of the matched-within-40
    r = np.hypot(dx - np.median(dx), dy - np.median(dy))
    print('    radial residual after removing median offset: quantiles 50/75/90/95 = %s' % np.percentile(r, [50, 75, 90, 95]).round(1))
    print('    radial raw: %s' % np.percentile(np.hypot(dx, dy), [50, 75, 90, 95]).round(1))
