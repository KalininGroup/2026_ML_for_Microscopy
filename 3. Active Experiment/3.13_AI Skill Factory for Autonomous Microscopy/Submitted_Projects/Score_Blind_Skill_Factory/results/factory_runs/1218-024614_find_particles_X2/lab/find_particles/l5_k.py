"""Offline F1 with module constants overridden (development only). usage: l5_k.py <skill.py> <pkl> NAME=value ..."""
import sys, pickle, math, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
name = sys.argv[2]
for a in sys.argv[3:]:
    k, v = a.split('='); setattr(mod, k, float(v))
D = pickle.load(open(LAB + name + '.pkl', 'rb')); tr = D['truth']; par = D['params']
tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
x0, y0 = D['x0y0']
res = mod._analyse(tiles, D['px'], 1024, x0, y0, par['size_nm'], par['aspect'], False)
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
print('%-10s %s true %3d found %3d matched %3d P %.3f R %.3f F1 %.4f' % (name, sys.argv[3:], len(ps), len(found), tp, prec, rec, f1))
