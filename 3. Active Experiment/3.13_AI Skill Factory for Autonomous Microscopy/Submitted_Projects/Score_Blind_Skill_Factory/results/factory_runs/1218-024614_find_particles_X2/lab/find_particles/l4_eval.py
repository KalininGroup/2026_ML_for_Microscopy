"""Offline F1 of a skill's _analyse on stored tiles (development only; truth only to score).
usage: l4_eval.py <skill.py> <seedfile> [<seedfile> ...]   seedfile = l4seed355 | seed273 ...   (pickles in the lab folder)"""
import sys, pickle, math, importlib.util, time
import numpy as np, os
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
for a in sys.argv[2:]:
    if a.startswith('env:'):
        k, v = a[4:].split('='); os.environ[k] = v
print('env', {k: os.environ[k] for k in ('TFC', 'TFR', 'FILLK', 'FILLPAD', 'SLACK') if k in os.environ})
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
for name in [a for a in sys.argv[2:] if not a.startswith('env:')]:
    D = pickle.load(open(LAB + name + '.pkl', 'rb')); tr = D['truth']; par = D['params']
    tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
    x0, y0 = D['x0y0']
    t0 = time.time()
    res = mod._analyse(tiles, D['px'], 1024, x0, y0, par['size_nm'], par['aspect'], False)
    dt = time.time() - t0
    ps = [p for p in tr if par['size_nm'][0] <= p['d'] <= par['size_nm'][1] and par['aspect'][0] <= p['a'] <= par['aspect'][1]
          and abs(p['x'] - x0 * 1e9) < 3000 and abs(p['y'] - y0 * 1e9) < 3000]
    found = [tuple(v) for v in res.get('positions_nm', [])]
    used = set(); tp = 0
    for (x, y) in found:
        for i, p in enumerate(ps):
            if i not in used and math.hypot(p['x'] - x, p['y'] - y) <= 0.5 * p['d'] + 5:
                used.add(i); tp += 1; break
    prec = tp / len(found) if found else 0.0; rec = tp / len(ps) if ps else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    print('%-12s %s true %3d found %3d matched %3d P %.3f R %.3f F1 %.4f  (%.1fs)  %s' % (
        name, par['size_nm'] + par['aspect'], len(ps), len(found), tp, prec, rec, f1, dt,
        {k: res[k] for k in ('edge_doublet_nm', 'returned_best_estimate_inside') if k in res}))
