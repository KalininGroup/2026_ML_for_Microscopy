"""Dump raw detections (stage frame) of the loop4 try0 detector for one stored seed, plus truth.
usage: a5_dump.py <seed> <skill.py>"""
import sys, pickle, importlib.util
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
seed = int(sys.argv[1])
spec = importlib.util.spec_from_file_location('skx', sys.argv[2])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = pickle.load(open(LAB + 'seed%d.pkl' % seed, 'rb'))
tr = D['truth']
print(type(tr), len(tr), tr[0] if isinstance(tr, list) else None)
tiles = [dict(ij=ij, x=np.asarray(img, dtype=np.float64)) for ij, img in D['tiles']]
x0, y0 = D['x0y0']
r = mod._analyse(tiles, D['px'], 1024, x0, y0, (0, 1e9), (0, 1e9), True)
det = np.array(r['detections'])
print(det.shape, 'keys', list(D.keys()))
pickle.dump(dict(det=det, truth=tr, px=D['px'], x0y0=D['x0y0']), open(LAB + 'a5_det%d.pkl' % seed, 'wb'))
