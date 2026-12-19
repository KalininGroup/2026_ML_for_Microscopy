"""Loop6/try2: live runs of a skill with a forced defocus, slot 13 (development only).
usage: l6_live.py <skill.py> <seed>:<defocus_um|auto> [...]
prints F1 etc. from the grader (details) plus own ground-truth tally."""
import sys, importlib.util, pickle, math, time
import numpy as np
sys.path.insert(0, '.')
from factory.twin import twin, bench

LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('skl6', sys.argv[1])
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
jobs = []
for a in sys.argv[2:]:
    s, d = a.split(':')
    jobs.append((int(s), None if d == 'auto' else float(d)))
with twin(slot=13) as port:
    for seed, dfu in jobs:
        m = sk.connect(port)
        params, truth = sk.prepare(m, 'find_particles', seed)
        t0 = time.time()
        kw = dict(params)
        if dfu is not None:
            kw['defocus_um'] = dfu
        res = mod.run(m, debug=True, **kw)
        dt = time.time() - t0
        ox, oy = truth['offset_nm']; cx, cy = truth['centre_nm']
        cx2, cy2 = cx + ox, cy + oy
        ps = sk._particles('MgO_Au_ZnO_powder', cx2 - 3000, cy2 - 3000, cx2 + 3000, cy2 + 3000)
        tr = [dict(x=p['x_nm'] - ox, y=p['y_nm'] - oy, d=p['equivalent_diameter_nm'], a=sk._aspect(p), shape=p.get('shape')) for p in ps]
        tag = '%d_%s' % (seed, 'auto' if dfu is None else ('%.1f' % dfu))
        pickle.dump(dict(params=params, truth=tr, tiles=res.get('tiles'), px=res.get('px'), x0y0=res.get('x0y0'), df=dfu),
                    open(LAB + 'l6_%s.pkl' % tag, 'wb'))
        ok, det = sk.check(m, 'find_particles', params, truth, res)
        keys = ['defocus_applied_um', 'fringe_period_nm', 'box_coverage', 'edge_doublet_nm', 'n_ring_bodies', 'rotation_deg', 'candidates_in_box',
                'returned_best_estimate_inside', 'returned_total', 'notes', 'error']
        print('=== seed', seed, 'df', dfu, params, 'ok', ok, det, '(%.0fs)' % dt)
        print({k: res.get(k) for k in keys})
        sys.stdout.flush()
