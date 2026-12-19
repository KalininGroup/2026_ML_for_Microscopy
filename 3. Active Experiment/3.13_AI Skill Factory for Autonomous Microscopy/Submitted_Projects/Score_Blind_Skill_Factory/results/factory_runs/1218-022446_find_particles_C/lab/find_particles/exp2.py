import importlib.util
from factory.twin import twin, bench
sk = bench()
R = '<repo>/results/factory_runs/1218-022446_find_particles_C/'
spec = importlib.util.spec_from_file_location("s3", R + "loop3/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
with twin(slot=31) as port:
    m = sk.connect(port)
    for seed in (246, 453, 210):
        params, truth = sk.prepare(m, "find_particles", seed)
        out = mod.run(m, **params)
        print(seed, params, sk.check(m, "find_particles", params, truth, out))
