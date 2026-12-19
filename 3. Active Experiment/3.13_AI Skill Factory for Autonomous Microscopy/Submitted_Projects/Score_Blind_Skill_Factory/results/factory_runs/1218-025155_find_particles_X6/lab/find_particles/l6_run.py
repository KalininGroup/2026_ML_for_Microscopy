"""Run the loop-4 try2 skill on given seeds (development only: uses ground truth to check)."""
import sys, time, json, pickle
sys.path.insert(0, 'external/repo')
import numpy as np
from factory.twin import twin, bench

B = '<repo>/results/factory_runs/1218-025155_find_particles_X6/'
LAB = B + 'lab/find_particles/'
src = open(B + 'loop4/find_particles/try2/skill.py').read()
ns = {'__name__': 'sk_t2'}
exec(compile(src, 'sk_t2', 'exec'), ns)
seeds = [int(s) for s in sys.argv[1:]]
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, 'find_particles', seed)
        print('seed', seed, 'params', params, flush=True)
        t0 = time.time()
        out = ns['run'](m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, 'find_particles', params, truth, out)
        print('seconds %.1f' % dt, 'ok', ok, det, flush=True)
        info = {k: v for k, v in out.items() if k != 'positions_nm'}
        for t in info.get('tiles', []):
            print('  tile', t)
        print({k: v for k, v in info.items() if k not in ('tiles',)})
        pickle.dump(dict(seed=seed, params=params, det=det, info=info, positions=out['positions_nm'], truth=truth),
                    open(LAB + 'l6_%d.pkl' % seed, 'wb'))
