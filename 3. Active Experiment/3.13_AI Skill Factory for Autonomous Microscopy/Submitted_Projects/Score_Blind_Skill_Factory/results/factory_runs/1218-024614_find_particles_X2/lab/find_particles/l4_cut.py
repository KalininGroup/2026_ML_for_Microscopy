"""Offline: for wanted particles that are detected but cut (or not detected), list est vs true (development only).
usage: l4_cut.py <skill.py> <seed>"""
import sys, pickle, math, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
seed = int(sys.argv[2])
D = pickle.load(open(LAB + 'l4seed%d.pkl' % seed, 'rb')); tr = D['truth']; par = D['params']
tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
x0, y0 = D['x0y0']
res = mod._analyse(tiles, D['px'], 1024, x0, y0, par['size_nm'], par['aspect'], True)
det = np.array(res['detections'])
# columns: x y eqd a de e_lo e_hi a_lo a_hi dA L W dark t ring area
t_nm = res['edge_doublet_nm']
print('t', t_nm, 'px', D['px'] * 1e9)
want = [p for p in tr if par['size_nm'][0] <= p['d'] <= par['size_nm'][1] and par['aspect'][0] <= p['a'] <= par['aspect'][1]
        and abs(p['x'] - x0 * 1e9) < 3000 and abs(p['y'] - y0 * 1e9) < 3000]
print('mat counts of wanted', {m: sum(1 for p in tr if p.get('shape') and 0) for m in []})
import collections
print('columns of truth keys: material? ', collections.Counter([ (p['shape']) for p in want]))
cut = []; nod = []
for p in want:
    dd = np.hypot(det[:, 0] - p['x'], det[:, 1] - p['y'])
    tol = 0.5 * p['d'] + 5
    ok = np.where(dd <= tol)[0]
    if len(ok) == 0:
        nod.append(p); continue
    j = ok[np.argmin(dd[ok])]
    inwin = det[j, 6] >= par['size_nm'][0] and det[j, 5] <= par['size_nm'][1] and det[j, 8] >= par['aspect'][0] and det[j, 7] <= par['aspect'][1]
    if not inwin:
        cut.append((p['d'], det[j]))
print('detected but cut:', len(cut))
print('  true d | est eqd | est asp | dA | L | W | dark | ring | area_px')
for d, r in sorted(cut, key=lambda c: c[0])[:60]:
    print('  %5.1f | %5.1f | %5.2f | %5.1f | %5.1f | %5.1f | %6.1f | %4.2f | %4d' % (d, r[2], r[3], r[9], r[10], r[11], r[12], r[14], r[15]))
