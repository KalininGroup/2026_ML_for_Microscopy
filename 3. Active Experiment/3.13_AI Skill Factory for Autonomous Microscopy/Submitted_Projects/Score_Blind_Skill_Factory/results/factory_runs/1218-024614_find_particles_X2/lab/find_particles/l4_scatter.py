"""Offline: how well do mask features predict the true size of cubes? (development only)
usage: l4_scatter.py <skill.py> <seedfile>"""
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
det = np.array(res['detections']); t = res['edge_doublet_nm']
# columns: x y eqd a de e_lo e_hi a_lo a_hi dA L W dark t ring area
cubes = [p for p in tr if p['shape'] == 'cube' and 25 <= p['d'] <= 80 and abs(p['x'] - x0 * 1e9) < 3000 and abs(p['y'] - y0 * 1e9) < 3000]
rows = []
for p in cubes:
    dd = np.hypot(det[:, 0] - p['x'], det[:, 1] - p['y'])
    ok = np.where(dd <= 0.5 * p['d'] + 5)[0]
    if len(ok) == 0: continue
    j = ok[np.argmin(dd[ok])]
    r = det[j]
    # compact, not swallowing: dA < 2 d and aspect small
    if r[9] > 2.0 * p['d'] or r[9] < 0.7 * p['d']: continue
    rows.append((p['d'], r[9], r[10], r[11], r[2], r[14], r[12], r[15]))
R = np.array(rows)
print(name, 't %.2f' % t, 'cubes 25-80 with a clean compact detection: %d of %d' % (len(R), len(cubes)))
d = R[:, 0]
for lab, f in (('dA', R[:, 1]), ('(L+W)/2', 0.5 * (R[:, 2] + R[:, 3])), ('sqrt(L*W)', np.sqrt(R[:, 2] * R[:, 3])), ('est eqd (model)', R[:, 4])):
    A = np.vstack([f, np.ones_like(f)]).T
    c, *_ = np.linalg.lstsq(A, d, rcond=None)
    resid = d - A @ c
    print('  %-16s fit d = %.2f f + %.1f   resid std %.2f nm   (corr %.3f)' % (lab, c[0], c[1], resid.std(), np.corrcoef(f, d)[0, 1]))
# model eqd vs true: bias and scatter
e = R[:, 4]
print('  model eqd - true d: median %.2f  std %.2f ; ratio median %.3f' % (np.median(e - d), np.std(e - d), np.median(e / d)))
# ring fraction effect
for lo, hi in ((0, 0.15), (0.15, 0.4), (0.4, 1.01)):
    s = (R[:, 5] >= lo) & (R[:, 5] < hi)
    if s.sum() > 3:
        print('  ring %.2f-%.2f: n %3d  model eqd - true: median %+.2f std %.2f   dA - 1.1*d_true... dA/d median %.2f' % (lo, hi, s.sum(), np.median(e[s] - d[s]), np.std(e[s] - d[s]), np.median(R[s, 1] / d[s])))
# by true d
for b0, b1 in ((25, 35), (35, 40), (40, 45), (45, 55), (55, 80)):
    s = (d >= b0) & (d < b1)
    if s.sum() > 3:
        print('  true d %d-%d: n %3d  model eqd median %.1f p10 %.1f p90 %.1f' % (b0, b1, s.sum(), np.median(e[s]), np.percentile(e[s], 10), np.percentile(e[s], 90)))
