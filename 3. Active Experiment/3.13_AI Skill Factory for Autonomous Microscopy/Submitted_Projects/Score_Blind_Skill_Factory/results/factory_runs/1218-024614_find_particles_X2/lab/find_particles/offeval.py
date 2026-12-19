"""Offline evaluation of a skill's _analyse on saved tiles + truth. usage: offeval.py <skill.py> [K_SIGMA] [ROD_FINE_ASP] [seeds...]"""
import sys, pickle, math, importlib.util, time
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
path = sys.argv[1]
spec = importlib.util.spec_from_file_location('skx', path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
if len(sys.argv) > 2 and hasattr(mod, 'K_SIGMA'):
    mod.K_SIGMA = float(sys.argv[2])
if len(sys.argv) > 3 and hasattr(mod, 'ROD_FINE_ASP'):
    mod.ROD_FINE_ASP = float(sys.argv[3])
seeds = [int(a) for a in sys.argv[4:]] or [273, 189]
tot = []
for seed in seeds:
    D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb')); P = D['params']; tr = D['truth']
    tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
    x0, y0 = D['x0y0']
    t0 = time.time()
    res = mod._analyse(tiles, D['px'], 1024, x0, y0, P['size_nm'], P['aspect'])
    want = [t for t in tr if P['size_nm'][0] <= t['d'] <= P['size_nm'][1] and P['aspect'][0] <= t['a'] <= P['aspect'][1]]
    used = set(); tp = 0
    for x, y in res['positions_nm']:
        for i, p in enumerate(want):
            if i not in used and math.hypot(p['x'] - x, p['y'] - y) <= 0.5 * p['d'] + 5:
                used.add(i); tp += 1; break
    f = len(res['positions_nm']); T = len(want)
    pr = tp / max(f, 1); rc = tp / max(T, 1); f1 = 2 * pr * rc / max(pr + rc, 1e-9)
    print('seed %d true %d found %d matched %d P %.2f R %.2f F1 %.3f (%.1fs)' % (seed, T, f, tp, pr, rc, f1, time.time() - t0))
    tot.append(f1)
print('mean F1 %.3f' % np.mean(tot))
