"""Run the try3 skill on one seed with ground-truth check (development only)."""
import sys, time, json, importlib.util
sys.path.insert(0, 'external/repo')
from factory.twin import twin, bench

B = '<repo>/results/factory_runs/1218-025155_find_particles_X6/'
spec = importlib.util.spec_from_file_location('sk3', B + 'loop3/find_particles/try3/skill.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, 'find_particles', seed)
    print('params', params, flush=True)
    t0 = time.time()
    out = mod.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, 'find_particles', params, truth, out)
    info = {k: v for k, v in out.items() if k != 'positions_nm'}
    print(json.dumps(info, default=float)[:3500])
    print('seconds %.1f' % dt, 'ok', ok, det)
