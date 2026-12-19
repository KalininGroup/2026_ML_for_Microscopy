"""Loop7/try1: live runs of a skill on slot 13 (development only); dumps tiles + truth to a pickle.
usage: l7_live.py <skill.py> <seed> [<seed> ...]"""
import sys, importlib.util, pickle, math, time
import numpy as np
sys.path.insert(0, '.')
from factory.twin import twin, bench

LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skl7', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(a) for a in sys.argv[2:]]
with twin(slot=13) as port:
    for seed in seeds:
        m = sk.connect(port)
        params, truth = sk.prepare(m, 'find_particles', seed)
        t0 = time.time()
        res = mod.run(m, debug=True, **params)
        dt = time.time() - t0
        ox, oy = truth['offset_nm']; cx, cy = truth['centre_nm']
        cx2, cy2 = cx + ox, cy + oy
        ps = sk._particles('MgO_Au_ZnO_powder', cx2 - 3000, cy2 - 3000, cx2 + 3000, cy2 + 3000)
        tr = [dict(x=p['x_nm'] - ox, y=p['y_nm'] - oy, d=p['equivalent_diameter_nm'], a=sk._aspect(p), shape=p.get('shape')) for p in ps]
        tag = '%d' % seed
        pickle.dump(dict(params=params, truth=tr, tiles=res.get('tiles'), px=res.get('px'), x0y0=res.get('x0y0')),
                    open(LAB + 'l7_%s.pkl' % tag, 'wb'))
        ok, det = sk.check(m, 'find_particles', params, truth, res)
        keys = ['box_coverage', 'edge_doublet_nm', 'n_ring_bodies', 'rotation_deg', 'links', 'links_dropped', 'axis_steps',
                'axis_steps_seen', 'candidates_in_box', 'returned_total', 'notes', 'error', 'step_nm']
        print('=== seed', seed, params, 'ok', ok, det, '(%.0fs)' % dt)
        print({k: res.get(k) for k in keys})
        sys.stdout.flush()
