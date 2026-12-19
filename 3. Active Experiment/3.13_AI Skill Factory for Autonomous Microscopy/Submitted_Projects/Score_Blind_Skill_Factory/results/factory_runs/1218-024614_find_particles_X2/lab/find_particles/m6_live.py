"""Loop6/try1: live run of the try1 skill on given seeds, slot 13 (development only).
usage: m6_live.py <seed> [<seed> ...]"""
import sys, importlib.util, pickle, json
import numpy as np
sys.path.insert(0, '.')
from factory.twin import twin, bench

LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk6', 'results/factory_runs/1218-024614_find_particles_X2/loop6/find_particles/try1/skill.py')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(a) for a in sys.argv[1:]]
with twin(slot=13) as port:
    for seed in seeds:
        m = sk.connect(port)
        params, truth = sk.prepare(m, 'find_particles', seed)
        res = mod.run(m, debug=True, **params)
        ox, oy = truth['offset_nm']; cx, cy = truth['centre_nm']
        cx2, cy2 = cx + ox, cy + oy
        ps = sk._particles('MgO_Au_ZnO_powder', cx2 - 3000, cy2 - 3000, cx2 + 3000, cy2 + 3000)
        tr = [dict(x=p['x_nm'] - ox, y=p['y_nm'] - oy, d=p['equivalent_diameter_nm'], a=sk._aspect(p), shape=p.get('shape')) for p in ps]
        pickle.dump(dict(params=params, truth=tr, tiles=res['tiles'], px=res['px'], x0y0=res['x0y0']), open(LAB + 'm6seed%d.pkl' % seed, 'wb'))
        ok, det = sk.check(m, 'find_particles', params, truth, res)
        keys = ['n_tiles', 'n_tiles_linked', 'raster_tiles_per_side', 'box_coverage', 'edge_doublet_nm', 'rotation_deg', 'candidates_in_box',
                'returned_best_estimate_inside', 'returned_total', 'notes', 'error', 'seconds']
        print('seed', seed, params, 'ok', ok, det)
        print({k: res.get(k) for k in keys})
