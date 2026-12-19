import importlib.util, sys
from factory.twin import twin, bench
sk = bench()
P = "<repo>/results/factory_runs/1218-022252_find_particles_B/loop3/find_particles/try3/skill.py"
spec = importlib.util.spec_from_file_location("s3", P); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
with twin(slot=25) as port:
    m = sk.connect(port)
    for seed in (398, 124):
        params, truth = sk.prepare(m, "find_particles", seed)
        out = mod.run(m, **params)
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print(seed, params, ok, det, out["n_detected"], round(out["seconds"], 1), flush=True)
