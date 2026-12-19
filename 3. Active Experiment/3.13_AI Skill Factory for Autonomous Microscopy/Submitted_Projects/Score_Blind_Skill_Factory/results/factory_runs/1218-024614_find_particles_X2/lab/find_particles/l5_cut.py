"""Loop5/try1: for wanted particles of a stored seed: detected-but-cut and no-detection cases (development only).
usage: l5_cut.py <skill.py> <pkl name>"""
import sys, pickle, math, importlib.util
import numpy as np
from scipy import ndimage as ndi
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skx', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = pickle.load(open(LAB + sys.argv[2] + '.pkl', 'rb')); tr = D['truth']; par = D['params']
tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
x0, y0 = D['x0y0']
res = mod._analyse(tiles, D['px'], 1024, x0, y0, par['size_nm'], par['aspect'], True)
det = np.array(res['detections'])
want = [p for p in tr if par['size_nm'][0] <= p['d'] <= par['size_nm'][1] and par['aspect'][0] <= p['a'] <= par['aspect'][1]
        and abs(p['x'] - x0 * 1e9) < 3000 and abs(p['y'] - y0 * 1e9) < 3000]
print('t', res['edge_doublet_nm'], 'wanted', len(want), 'det', len(det))
print('true_d  est_eqd  dA   L    W   dark  ring  | nearest det dist; n dets within 1.0*d')
cut = []; nod = []
for p in want:
    dd = np.hypot(det[:, 0] - p['x'], det[:, 1] - p['y'])
    tol = 0.5 * p['d'] + 5
    ok = np.where(dd <= tol)[0]
    near = int((dd <= 1.0 * p['d']).sum())
    if len(ok) == 0:
        nod.append((p['d'], dd.min(), near)); continue
    j = ok[np.argmin(dd[ok])]
    inwin = det[j, 6] >= par['size_nm'][0] and det[j, 5] <= par['size_nm'][1] and det[j, 8] >= par['aspect'][0] and det[j, 7] <= par['aspect'][1]
    if not inwin:
        cut.append((p['d'], det[j, 2], det[j, 9], det[j, 10], det[j, 11], det[j, 12], det[j, 14], dd[j], near))
print('CUT (detected, not in window): %d' % len(cut))
for c in sorted(cut)[:45]:
    print('  d %5.1f est %5.1f dA %5.1f L %5.1f W %5.1f dark %5.1f ring %.2f dist %4.1f near %d' % c)
print('NODET: %d' % len(nod))
for c in sorted(nod)[:40]:
    print('  d %5.1f nearest det %6.1f  ndets within d: %d' % c)
# local contrast of undetected true particles: peak |dev| in sigma inside radius d/2, tile with the particle most central
pxn = D['px'] * 1e9
# build a global mosaic position map is complex; use _analyse offsets instead: re-derive via detections not available -> skip
