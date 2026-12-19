"""Dump raw detections of the Loop 3 try2 detector (with t_nm, ring) for one stored seed. usage: b1_dump.py <seed>"""
import sys, pickle, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
SK = 'results/factory_runs/1218-024614_find_particles_X2/loop3/find_particles/try2/skill.py'
seed = int(sys.argv[1])
spec = importlib.util.spec_from_file_location('skx', SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb'))
pxn = D['px'] * 1e9
tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
x0, y0 = D['x0y0']
# the stored tiles were normalised with the older _prep; re-normalise is not possible (raw lost), use as is
r = mod._analyse(tiles, D['px'], 1024, x0, y0, (0, 1e9), (0, 1e9), True)
det = np.array(r['detections'])
print(seed, det.shape, 't', r.get('edge_doublet_nm'), 'rot', r.get('rotation_deg'), 'rings', r.get('n_ring_bodies'))
pickle.dump(dict(det=det, truth=D['truth'], px=D['px'], x0y0=D['x0y0'], t=r.get('edge_doublet_nm')), open(LAB + 'b1_det%d.pkl' % seed, 'wb'))
