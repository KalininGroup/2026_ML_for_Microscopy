"""Loop7: registration stress test. Adds independent Gaussian noise (multiple of each tile's own sd) to the stored tiles
and checks whether the axes are still measured correctly (true rotation is 6.2286 deg, development knowledge only).
usage: l7_stress.py <skill.py> <pickle> <noise multiplier> <n repeats>"""
import sys, pickle, math, time, importlib.util, inspect
import numpy as np
LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skl7', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
D = pickle.load(open(LAB + sys.argv[2], 'rb'))
mult = float(sys.argv[3]); rep = int(sys.argv[4])
px = D['px']; x0, y0 = D['x0y0']; p = D['params']
new = 'step_nm' in inspect.signature(mod._analyse).parameters
# registration only: replace the detection by a stub so that the test is fast
mod._detect = lambda *a, **k: []
ok = 0
for r in range(rep):
    rng = np.random.default_rng(100 + r)
    tiles = []
    for ij, x in D['tiles']:
        x = x.astype(np.float64)
        tiles.append(dict(ij=ij, x=x + rng.normal(0, mult * x.std(), x.shape)))
    if new:
        res = mod._analyse(tiles, px, 1024, x0, y0, p['size_nm'], p['aspect'], 2104.5491425279997, False)
    else:
        res = mod._analyse(tiles, px, 1024, x0, y0, p['size_nm'], p['aspect'], False)
    rot = res.get('rotation_deg')
    good = rot is not None and abs(rot - 6.2286) < 0.1 and res['n_tiles_linked'] == 9
    ok += int(good)
    print('noise x%.1f rep %d: linked %s links %s dropped %s rot %s err %s -> %s' % (
        mult, r, res['n_tiles_linked'], res['links'], res['links_dropped'],
        None if rot is None else round(rot, 3), res.get('error'), 'GOOD' if good else 'BAD'))
    sys.stdout.flush()
print('RESULT', sys.argv[1].split('/')[-3], 'noise', mult, 'good', ok, 'of', rep)
