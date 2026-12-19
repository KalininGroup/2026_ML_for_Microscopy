"""Loop4/try3 experiment 1: run loop4/try2 skill in debug mode on given seeds, store tiles + truth (development only).
usage: l4_dump.py <seed> [<seed> ...]"""
import sys, importlib.util, pickle, math
import numpy as np
sys.path.insert(0, '.')
from factory.twin import twin, bench

LAB = 'results/factory_runs/1218-024614_find_particles_X2/lab/find_particles/'
spec = importlib.util.spec_from_file_location('sk4', 'results/factory_runs/1218-024614_find_particles_X2/loop4/find_particles/try2/skill.py')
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
        tr = []
        for p in ps:
            tr.append(dict(x=p['x_nm'] - ox, y=p['y_nm'] - oy, d=p['equivalent_diameter_nm'], a=sk._aspect(p), size=p['size_nm'],
                           shape=p.get('shape'), keys=list(p.keys())))
        pickle.dump(dict(params=params, truth=tr, res={k: v for k, v in res.items() if k != 'tiles'},
                         tiles=res['tiles'], px=res['px'], x0y0=res['x0y0'], offset=(ox, oy)), open(LAB + 'l4seed%d.pkl' % seed, 'wb'))
        ok, det = sk.check(m, 'find_particles', params, truth, res)
        print('seed', seed, params, 'n truth all', len(tr), 'time %.1f' % res['seconds'], 'ok', ok, det)
        print('keys', tr[0]['keys'], tr[0]['size'], tr[0]['shape'])
