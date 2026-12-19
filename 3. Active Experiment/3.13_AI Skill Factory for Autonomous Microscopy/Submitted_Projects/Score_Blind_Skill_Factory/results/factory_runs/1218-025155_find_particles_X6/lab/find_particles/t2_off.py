"""Position error of the returned points vs the true particles, binned by region (development only)."""
import pickle
import sys
import numpy as np
from scipy.spatial import cKDTree

LAB = 'results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/'
tag, seed = sys.argv[1], int(sys.argv[2])
r = pickle.load(open(LAB + '%s_seed%d.pkl' % (tag, seed), 'rb'))
cx, cy = r['centre']
T = np.array([(t['x'] - cx, t['y'] - cy) for t in r['truth']])
deq = np.array([t['deq'] for t in r['truth']])
P = np.array(r['out']['positions_nm']) - np.array([cx, cy])
tree = cKDTree(T)
dist, j = tree.query(P)
ok = dist < 45
print('returned', len(P), 'within 45 nm of any particle', int(ok.sum()), 'expected by chance ~',
      round(len(P) * len(T) / (9000.0 ** 2) * np.pi * 45 ** 2, 1))
off = P - T[j]
for name, sel in (('x<-1000', P[:, 0] < -1000), ('|x|<1000', abs(P[:, 0]) < 1000), ('x>1000', P[:, 0] > 1000)):
    for name2, sel2 in (('y<-1000', P[:, 1] < -1000), ('|y|<1000', abs(P[:, 1]) < 1000), ('y>1000', P[:, 1] > 1000)):
        s = sel & sel2 & ok
        if s.sum() > 3:
            print('%-9s %-9s n %3d  of %3d  median offset (%.1f, %.1f) nm' % (name, name2, s.sum(), (sel & sel2).sum(), *np.median(off[s], axis=0)))
