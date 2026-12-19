"""Offline smoke test of try2 on the stored tiles of one seed: run _analyse for the real queries and score it."""
import sys, pickle, math, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk2', 'results/factory_runs/1218-024614_find_particles_X2/loop4/find_particles/try2/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = int(sys.argv[1])
D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); tr = D['truth']
tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
x0, y0 = D['x0y0']
for size, asp in [([10, 30], [3, 50]), ([20, 60], [1, 1.6])]:
    r = mod._analyse(tiles, D['px'], 1024, x0, y0, size, asp, False)
    want = [t for t in tr if size[0] <= t['d'] <= size[1] and asp[0] <= t['a'] <= asp[1]]
    used = set(); tp = 0
    for x, y in r['positions_nm']:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p['x'] - (x - 0), p['y'] - y) <= 0.5 * p['d'] + 5:
                used.add(i); tp += 1; break
    f = len(r['positions_nm']); T = len(want)
    pr = tp / max(f, 1); rc = tp / max(T, 1)
    print(size, asp, 'true', T, 'found', f, 'matched', tp, 'F1 %.3f' % (2 * pr * rc / max(pr + rc, 1e-9)),
          {k: r[k] for k in ('candidates_in_box', 'candidates_by_eqd_nm', 'candidates_elongated', 'returned_best_estimate_inside', 'returned_total')})
