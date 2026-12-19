"""Loop5/try1: compare size estimators for compact detections against truth (development only).
usage: l5_est.py <skill.py> <pkl> [<pkl>...]"""
import sys, pickle, math, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
rows = []
for name in sys.argv[2:]:
    D = pickle.load(open(LAB + name + '.pkl', 'rb')); tr = D['truth']; par = D['params']
    tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
    x0, y0 = D['x0y0']
    res = mod._analyse(tiles, D['px'], 1024, x0, y0, par['size_nm'], par['aspect'], True)
    det = np.array(res['detections']); tpop = res['edge_doublet_nm']
    print(name, par, 'tpop', tpop, 'ndet', len(det))
    for p in tr:
        if abs(p['x'] - x0 * 1e9) > 3000 or abs(p['y'] - y0 * 1e9) > 3000:
            continue
        dd = np.hypot(det[:, 0] - p['x'], det[:, 1] - p['y'])
        j = int(np.argmin(dd))
        if dd[j] > 0.5 * p['d'] + 5:
            continue
        d = det[j]
        # only compact detections (aspect est 1.0 branch)
        if d[3] != 1.0:
            continue
        rows.append((p['d'], p['a'], p['shape'], d[9], d[10], d[11], d[12], d[13], d[14], d[15], tpop))
print('n compact matched', len(rows))
R = np.array([(r[0], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[10]) for r in rows])
shape = np.array([r[2] for r in rows])
td, dA, L, W, dark, tb, ring, area, tpop = R.T
ks = {'cube': 1.10, 'sphere': 1.00}
dtrue_area = np.array([td[i] / (1.2407 if shape[i] == 'cube' else 1.0) * (1.128 if shape[i] == 'cube' else 1.0) for i in range(len(td))])
# area-equivalent true diameter of the projection (cube side s = d/1.2407, dA = 1.128 s)
print('mask dA - true dA: median %.1f  (tpop median %.1f)' % (np.median(dA - dtrue_area), np.median(tpop)))
for lab, sel in (('ring>=0.25', ring >= 0.25), ('ring<0.25', ring < 0.25), ('all', ring >= 0)):
    s = sel & (td >= 25) & (td <= 80)
    if s.sum() == 0:
        continue
    di = dA * np.sqrt(np.clip(ring, 0, 1))
    est = {'2t_pop (current)': dA - 2 * tpop, '1t_pop': dA - tpop, '1t_body': dA - tb, '(do+di)/2': 0.5 * (dA + di),
           '1.5t_pop': dA - 1.5 * tpop}
    print(lab, 'n', s.sum(), 'shape counts', {k: int((shape[s] == k).sum()) for k in ('cube', 'sphere', 'rod')})
    for k, v in est.items():
        r = 1.05 * v[s] / td[s]
        print('   %-18s est/true eqd median %.3f  p10 %.3f p90 %.3f  mean abs rel err %.3f' % (k, np.median(r), np.percentile(r, 10), np.percentile(r, 90), np.mean(np.abs(r - 1))))
# by true size bin for the ring-based estimator
di = dA * np.sqrt(np.clip(ring, 0, 1))
for b0, b1 in ((20, 30), (30, 40), (40, 50), (50, 60), (60, 90)):
    s = (td >= b0) & (td < b1)
    if s.sum() < 3:
        continue
    for lab, est in (('2t', dA - 2 * tpop), ('1t_pop', dA - tpop), ('ringmean', np.where(ring >= 0.25, 0.5 * (dA + di), dA - tpop))):
        r = 1.05 * est[s] / td[s]
        print('bin %d-%d n %3d %-9s median %.3f  p10 %.3f p90 %.3f' % (b0, b1, s.sum(), lab, np.median(r), np.percentile(r, 10), np.percentile(r, 90)))
