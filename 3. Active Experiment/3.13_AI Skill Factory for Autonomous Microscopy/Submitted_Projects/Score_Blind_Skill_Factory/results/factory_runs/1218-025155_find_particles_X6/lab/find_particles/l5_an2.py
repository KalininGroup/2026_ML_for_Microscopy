import sys, math, pickle, collections
import numpy as np
from scipy.spatial import cKDTree
LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
d = pickle.load(open(LAB + 'l5_blob_%s.pkl' % sys.argv[1], 'rb'))
ps, dbg, par, tr = d['ps'], d['dbg'], d['params'], d['truth']
ox, oy = tr['offset_nm']; cx, cy = tr['centre_nm']
def asp(p):
    s = p['size_nm']; return s['L'] / max(s.get('d', 1.0), 1e-6) if 'L' in s else 1.0
def wanted(p):
    return par['size_nm'][0] <= p['equivalent_diameter_nm'] <= par['size_nm'][1] and par['aspect'][0] <= asp(p) <= par['aspect'][1]
P = np.array([[p['x_nm'] - ox, p['y_nm'] - oy] for p in ps])
B = np.array([[cx + f['x'], cy + f['y']] for f in dbg])
dist, idx = cKDTree(P).query(B)
lab = []
for f, di, ii in zip(dbg, dist, idx):
    p = ps[ii]
    hit = di <= 0.5 * p['equivalent_diameter_nm'] + 5
    lab.append(2 if (hit and wanted(p)) else (1 if hit else 0))
lab = np.array(lab)
deq = np.array([f['deq'] for f in dbg]); a = np.array([f['asp'] for f in dbg]); pk = np.array([f.get('peak', 0) for f in dbg]); sol = np.array([f.get('sol', 0) for f in dbg])
u = np.array([f['u'] for f in dbg]); inwin = np.array([abs(f['x']) <= 3000 and abs(f['y']) <= 3000 for f in dbg])
lo, hi = par['size_nm']; al, ah = par['aspect']
cur = inwin & (deq + u >= lo) & (deq - u <= hi) & (a <= min(2.0, 1.3 * ah))
print('current selection', cur.sum(), 'wanted hits', (lab[cur] == 2).sum(), 'other particle', (lab[cur] == 1).sum(), 'none', (lab[cur] == 0).sum())
print('blobs in window', inwin.sum(), 'wanted hit', (lab[inwin] == 2).sum(), 'n wanted', sum(wanted(p) for p in ps))
for name, v, edges in (('peak/sigma', pk, [0, 5, 6, 7, 8, 10, 12, 16, 25, 1e9]), ('solidity', sol, [0, .7, .8, .85, .9, .95, 1.01]), ('deq', deq, [0, 20, 30, 40, 50, 60, 80, 100, 130, 1e9]), ('asp', a, [0, 1.2, 1.4, 1.6, 1.8, 2.0, 3, 1e9])):
    print(name)
    for l0, h0 in zip(edges[:-1], edges[1:]):
        s = cur & (v >= l0) & (v < h0)
        if s.sum(): print('   %6.1f-%6.1f n %4d wanted %3d other %3d none %3d  precision %.2f' % (l0, h0, s.sum(), (lab[s] == 2).sum(), (lab[s] == 1).sum(), (lab[s] == 0).sum(), (lab[s] == 2).mean()))
