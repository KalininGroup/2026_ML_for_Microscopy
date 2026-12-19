"""Where is the recall lost for the round 40-120 and rod 40-120 queries? (stored seeds, Loop 3 detector, try1 size model)"""
import math
import numpy as np
import sys
sys.path.insert(0, 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles')
from b1_eval import DATA, classify, PXN

for name, size, asp in (('round 40-120', [40, 120], [1, 1.6]), ('rod 40-120', [40, 120], [3, 50]), ('round 20-60', [20, 60], [1, 1.6])):
    tot = nocand = cut = ok = 0
    est_ratio = []
    for seed, D in DATA.items():
        det, tr, t = D['det'], D['truth'], D['t']
        x0, y0 = D['x0y0']
        for q in tr:
            if not (size[0] <= q['d'] <= size[1] and asp[0] <= q['a'] <= asp[1]):
                continue
            if abs(q['x'] - x0 * 1e9) > 3000 or abs(q['y'] - y0 * 1e9) > 3000:
                continue
            tot += 1
            d2 = np.hypot(det[:, 0] - q['x'], det[:, 1] - q['y'])
            k = int(np.argmin(d2))
            if d2[k] > 0.5 * q['d'] + 5:
                nocand += 1
                continue
            r = det[k]
            ca = classify(r[9], r[10], r[11], t, 2.0, 1.05, 1.0, slack=0.5)
            if ca is None:
                cut += 1; continue
            e, a, elo, ehi, alo, ahi = ca
            est_ratio.append(e / q['d'])
            if ehi >= size[0] and elo <= size[1] and ahi >= asp[0] and alo <= asp[1]:
                ok += 1
            else:
                cut += 1
    print('%s: wanted %d | no candidate %d (%.0f%%) | candidate but cut %d (%.0f%%) | returned-ok %d (%.0f%%) | est/true med %.2f'
          % (name, tot, nocand, 100 * nocand / tot, cut, 100 * cut / tot, ok, 100 * ok / tot, np.median(est_ratio)))
    # candidate-recall by true size for the round query
    if name.startswith('round 40'):
        for lo, hi in ((40, 50), (50, 60), (60, 90), (90, 130)):
            n = c = 0
            for seed, D in DATA.items():
                det, tr = D['det'], D['truth']
                x0, y0 = D['x0y0']
                for q in tr:
                    if lo <= q['d'] < hi and 1 <= q['a'] <= 1.6 and abs(q['x'] - x0 * 1e9) <= 3000 and abs(q['y'] - y0 * 1e9) <= 3000:
                        n += 1
                        d2 = np.hypot(det[:, 0] - q['x'], det[:, 1] - q['y'])
                        c += d2.min() <= 0.5 * q['d'] + 5
            print('   d %d-%d: n %d candidate recall %.2f' % (lo, hi, n, c / max(n, 1)))
