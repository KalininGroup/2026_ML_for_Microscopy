"""Loop6/try1 offline: why are detected wanted round particles cut? (development only; truth only to explain)
usage: m6_cut.py <skill.py> <pickle name> """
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
det = np.array(res['detections'])
print(name, par, 'ndet', len(det), 'returned', res['returned_total'], 't', res['edge_doublet_nm'])
# det cols: 0 x,1 y,2 eqd,3 a,4 de,5 e_lo,6 e_hi,7 a_lo,8 a_hi,9 dA,10 L,11 W,12 dark,13 t,14 ring,15 area
want = [p for p in tr if par['size_nm'][0] <= p['d'] <= par['size_nm'][1] and par['aspect'][0] <= p['a'] <= par['aspect'][1]
        and abs(p['x'] - x0 * 1e9) < 3000 and abs(p['y'] - y0 * 1e9) < 3000]
print('wanted', len(want), 'shapes', {s: sum(1 for p in want if p['shape'] == s) for s in ('cube', 'sphere', 'rod')})
rows = []
for p in want:
    dd = np.hypot(det[:, 0] - p['x'], det[:, 1] - p['y'])
    tol = 0.5 * p['d'] + 5
    ok = np.where(dd <= tol)[0]
    if len(ok) == 0:
        continue
    j = ok[np.argmin(dd[ok])]
    d = det[j]
    inwin = (d[6] >= par['size_nm'][0] and d[5] <= par['size_nm'][1] and d[8] >= par['aspect'][0] and d[7] <= par['aspect'][1])
    rows.append((p['d'], p['shape'], d[2], d[3], d[9], d[10], d[11], d[12], d[14], d[15], inwin, len(ok)))
rows_c = [r for r in rows if not r[10]]
print('detected', len(rows), 'cut', len(rows_c))
print(' cut reasons: asp>1.6 (rod branch):', sum(1 for r in rows_c if r[3] > 1.6), ' compact too small:', sum(1 for r in rows_c if r[3] <= 1.6 and r[2] < 40),
      ' compact too big:', sum(1 for r in rows_c if r[3] <= 1.6 and r[2] > 120))
print(' cut rows: trued, est eqd, asp, dA, L, W, dark, ring, area, nmatchdet')
for r in sorted(rows_c, key=lambda r: r[0])[:60]:
    print('  %5.1f %-6s est %6.1f a %4.2f dA %6.1f L %6.1f W %6.1f dark %6.1f ring %4.2f area %5d n %d' % (r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], r[11]))
ok_rows = [r for r in rows if r[10]]
print('passing rows: median est/true %.2f ; dA/true median %.2f ; ring median %.2f ; dark median %.2f' % (
    np.median([r[2] / r[0] for r in ok_rows]), np.median([r[4] / r[0] for r in ok_rows]), np.median([r[8] for r in ok_rows]), np.median([r[7] for r in ok_rows])))
