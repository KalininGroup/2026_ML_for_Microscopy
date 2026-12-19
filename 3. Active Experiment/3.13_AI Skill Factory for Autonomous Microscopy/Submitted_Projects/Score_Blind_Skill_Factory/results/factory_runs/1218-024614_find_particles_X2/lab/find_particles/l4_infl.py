"""Offline: what predicts the mask inflation (dA - true projected diameter) of cubes? (development only)
usage: l4_infl.py <skill.py> <seedfile>"""
import sys, pickle, math, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
name = sys.argv[2]
D = pickle.load(open(LAB + name + '.pkl', 'rb')); tr = D['truth']; par = D['params']
tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
x0, y0 = D['x0y0']
res = mod._analyse(tiles, D['px'], 1024, x0, y0, par['size_nm'], par['aspect'], True)
det = np.array(res['detections']); tpop = res['edge_doublet_nm']
cubes = [p for p in tr if p['shape'] == 'cube' and 30 <= p['d'] <= 80 and abs(p['x'] - x0 * 1e9) < 3000 and abs(p['y'] - y0 * 1e9) < 3000]
rows = []
for p in cubes:
    dd = np.hypot(det[:, 0] - p['x'], det[:, 1] - p['y'])
    ok = np.where(dd <= 0.5 * p['d'] + 5)[0]
    if len(ok) == 0: continue
    j = ok[np.argmin(dd[ok])]; r = det[j]
    if r[9] > 2.0 * p['d'] or r[9] < 0.7 * p['d']: continue
    dA_true = p['d'] / 1.2407 * math.sqrt(4 / math.pi)       # projected-area-equivalent diameter of a cube
    rows.append((p['d'], r[9] - dA_true, r[13], r[14], r[12], r[15], r[9]))
R = np.array(rows)
print(name, 'tpop %.2f' % tpop, 'n', len(R))
for lo, hi in ((0, 0.15), (0.15, 0.4), (0.4, 1.01)):
    s = (R[:, 3] >= lo) & (R[:, 3] < hi)
    if s.sum() < 6: continue
    infl, tb, dark = R[s, 1], R[s, 2], R[s, 4]
    print(' ring %.2f-%.2f n %3d: inflation (dA - dA_true) median %.1f std %.1f | per-body t median %.1f | corr(infl,t_b) %.2f corr(infl,dark) %.2f | median infl/tpop %.2f' % (
        lo, hi, s.sum(), np.median(infl), infl.std(), np.median(tb), np.corrcoef(infl, tb)[0, 1], np.corrcoef(infl, dark)[0, 1], np.median(infl) / tpop))
    # regress infl on t_b and dark
    A = np.vstack([tb, dark, np.ones_like(tb)]).T
    c, *_ = np.linalg.lstsq(A, infl, rcond=None)
    print('    infl ~ %.2f t_b + %.2f dark + %.1f : resid std %.2f' % (c[0], c[1], c[2], (infl - A @ c).std()))
    for q in (0.25, 0.5, 0.75):
        pass
    # dark terciles
    qs = np.quantile(dark, [0, 1 / 3, 2 / 3, 1])
    for a, b in zip(qs[:-1], qs[1:]):
        ss = (dark >= a) & (dark <= b)
        print('      dark %.1f..%.1f: n %d infl median %.1f' % (a, b, ss.sum(), np.median(infl[ss])))
