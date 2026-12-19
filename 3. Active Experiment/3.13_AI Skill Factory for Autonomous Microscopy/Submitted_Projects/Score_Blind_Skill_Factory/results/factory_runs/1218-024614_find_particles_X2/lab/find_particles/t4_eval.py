"""Offline eval of a skill on stored seeds 273 / 189 for 6 queries, for several SPLIT_H_NM values (the real accept rule).
usage: t4_eval.py <skill.py> h1,h2,..."""
import sys, pickle, math, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
HS = [float(x) for x in sys.argv[2].split(',')]
QUERIES = [([10, 30], [3, 50]), ([20, 60], [3, 50]), ([40, 120], [3, 50]),
           ([10, 30], [1, 1.6]), ([20, 60], [1, 1.6]), ([40, 120], [1, 1.6])]
for h in HS:
    mod.SPLIT_H_NM = h
    allf = []
    line = []
    for seed in (273, 189):
        D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); tr = D['truth']
        tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
        x0, y0 = D['x0y0']
        for size, asp in QUERIES:
            r = mod._analyse(tiles, D['px'], 1024, x0, y0, size, asp, False)
            pos = r['positions_nm']
            want = [t for t in tr if size[0] <= t['d'] <= size[1] and asp[0] <= t['a'] <= asp[1]]
            used = set(); tp = 0
            for x, y in pos:
                for i, p in enumerate(want):
                    if i not in used and math.hypot(p['x'] - x, p['y'] - y) <= 0.5 * p['d'] + 5:
                        used.add(i); tp += 1; break
            f = len(pos); T = len(want)
            pr = tp / max(f, 1); rc = tp / max(T, 1); f1 = 2 * pr * rc / max(pr + rc, 1e-9)
            allf.append(f1); line.append('%d/%d/%d:%.2f' % (T, f, tp, f1))
    print('H %.1f nm: mean F1 %.3f  >=0.6: %d/12  min %.3f' % (h, np.mean(allf), sum(v >= 0.6 for v in allf), min(allf)))
    print('   ' + '  '.join(line))
