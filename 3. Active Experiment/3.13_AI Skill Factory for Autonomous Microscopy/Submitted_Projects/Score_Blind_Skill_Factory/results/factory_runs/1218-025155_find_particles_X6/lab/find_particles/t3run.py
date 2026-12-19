import importlib.util
import json
import sys
import time

sys.path.insert(0, 'external/repo')
from factory.twin import twin, bench

SK = 'results/factory_runs/1218-025155_find_particles_X6/loop2/find_particles/try3/skill.py'
spec = importlib.util.spec_from_file_location('t3', SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    for seed in [int(x) for x in sys.argv[1:]]:
        params, truth = sk.prepare(m, 'find_particles', seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, 'find_particles', params, truth, out)
        print(seed, params, 'sec %.1f' % dt, 'ok', ok, json.dumps(det, default=float), flush=True)
        for k in ('log', 'n_detected', 'n_in_window', 'n_returned', 'register_quality', 'error', 'warning', 'ok', 'n_images'):
            print('   ', k, out.get(k), flush=True)
