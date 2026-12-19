"""Offline: _analyse(debug=True) once per stored seed; score 6 queries for several uncertainty fractions FR.
usage: l3_eval3.py <skill.py> FR1,FR2,..  (FR = fraction of the +-1 px interval used in the acceptance)"""
import sys, pickle, math, importlib.util, time
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
FRS = [float(x) for x in sys.argv[2].split(',')]
QUERIES = [([10, 30], [3, 50]), ([20, 60], [3, 50]), ([40, 120], [3, 50]),
           ([10, 30], [1, 1.6]), ([20, 60], [1, 1.6]), ([40, 120], [1, 1.6])]
res_all = {fr: [] for fr in FRS}
for seed in (273, 189):
    D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); tr = D['truth']
    tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
    x0, y0 = D['x0y0']
    res = mod._analyse(tiles, D['px'], 1024, x0, y0, [0, 1e9], [0, 1e9], True)
    dets = res['detections']
    for fr in FRS:
        for size, asp in QUERIES:
            want = [t for t in tr if size[0] <= t['d'] <= size[1] and asp[0] <= t['a'] <= asp[1]]
            pos = []
            for d in dets:
                e, a, elo, ehi, alo, ahi = d[2], d[3], d[5], d[6], d[7], d[8]
                elo = e - fr * (e - elo); ehi = e + fr * (ehi - e); alo = a - fr * (a - alo); ahi = a + fr * (ahi - a)
                if ehi >= size[0] and elo <= size[1] and ahi >= asp[0] and alo <= asp[1] \
                        and abs(d[0] - x0 * 1e9) <= 3000 and abs(d[1] - y0 * 1e9) <= 3000:
                    pos.append((d[0], d[1]))
            used = set(); tp = 0
            for x, y in pos:
                for i, p in enumerate(want):
                    if i not in used and math.hypot(p['x'] - x, p['y'] - y) <= 0.5 * p['d'] + 5:
                        used.add(i); tp += 1; break
            f = len(pos); T = len(want)
            pr = tp / max(f, 1); rc = tp / max(T, 1); f1 = 2 * pr * rc / max(pr + rc, 1e-9)
            res_all[fr].append(f1)
            print('FR %.2f seed %d %s %s true %d found %d matched %d P %.2f R %.2f F1 %.3f' % (fr, seed, size, asp, T, f, tp, pr, rc, f1))
for fr in FRS:
    v = res_all[fr]
    print('FR %.2f mean F1 %.3f   n>=0.6: %d / %d   min %.3f' % (fr, np.mean(v), sum(x >= 0.6 for x in v), len(v), min(v)))
