"""Offline: run a skill's _analyse(debug=True) once per stored seed, then score all 6 query types from the detections.
usage: l3_eval.py <skill.py> [NAME=value ...]"""
import sys, pickle, math, importlib.util, time
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
path = sys.argv[1]
spec = importlib.util.spec_from_file_location('skx', path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
import itertools
SW = []
for a in sys.argv[2:]:
    k, v = a.split('='); SW.append((k, [float(x) for x in v.split(',')]))
QUERIES = [([10, 30], [3, 50]), ([20, 60], [3, 50]), ([40, 120], [3, 50]),
           ([10, 30], [1, 1.6]), ([20, 60], [1, 1.6]), ([40, 120], [1, 1.6])]
for combo in itertools.product(*[[(k, x) for x in xs] for k, xs in SW]):
    for k, x in combo:
        setattr(mod, k, x)
    print('=== ', combo)
    allf = []
    for seed in (273, 189):
        D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); tr = D['truth']
        tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
        x0, y0 = D['x0y0']
        t0 = time.time()
        res = mod._analyse(tiles, D['px'], 1024, x0, y0, [0, 1e9], [0, 1e9], True)
        dets = res['detections']
        for size, asp in QUERIES:
            want = [t for t in tr if size[0] <= t['d'] <= size[1] and asp[0] <= t['a'] <= asp[1]]
            pos = [(d[0], d[1]) for d in dets if size[0] <= d[2] <= size[1] and asp[0] <= d[3] <= asp[1]
                   and abs(d[0] - x0 * 1e9) <= 3000 and abs(d[1] - y0 * 1e9) <= 3000]
            used = set(); tp = 0
            for x, y in pos:
                for i, p in enumerate(want):
                    if i not in used and math.hypot(p['x'] - x, p['y'] - y) <= 0.5 * p['d'] + 5:
                        used.add(i); tp += 1; break
            f = len(pos); T = len(want)
            pr = tp / max(f, 1); rc = tp / max(T, 1); f1 = 2 * pr * rc / max(pr + rc, 1e-9)
            allf.append(f1)
            print('seed %d %s %s true %d found %d matched %d P %.2f R %.2f F1 %.3f' % (seed, size, asp, T, f, tp, pr, rc, f1))
        print('t_pop', res.get('edge_doublet_nm'), '(%.1fs)' % (time.time() - t0))
    print('mean F1 %.3f   n>=0.6: %d / %d' % (np.mean(allf), sum(f >= 0.6 for f in allf), len(allf)))
