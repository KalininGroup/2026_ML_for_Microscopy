"""live run of try1 on the twin: usage live1.py <seed> [<seed> ...]"""
import sys, time, importlib.util, json
from factory.twin import twin, bench

path = 'results/factory_runs/1218-024614_find_particles_X2/loop2/find_particles/try1/skill.py'
spec = importlib.util.spec_from_file_location('sk1', path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
with twin(slot=13) as port:
    m = sk.connect(port)
    for a in sys.argv[1:]:
        if '=' in a:
            setattr(mod, a.split('=')[0], float(a.split('=')[1]))
    for seed in [int(a) for a in sys.argv[1:] if '=' not in a]:
        params, truth = sk.prepare(m, "find_particles", seed)
        before = sk.metrics(m)
        t0 = time.time()
        res = mod.run(m, **params)
        dt = time.time() - t0
        after = sk.metrics(m)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        small = {k: v for k, v in res.items() if k not in ("positions_nm",)}
        print(seed, params, "ok", ok, det, "%.1fs" % dt)
        print(json.dumps(small, default=str)[:1500])
        print("defocus before/after", before.get("defocus_nm"), after.get("defocus_nm"), "stage", before.get("stageTilt_deg"))
