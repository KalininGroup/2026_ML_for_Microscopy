import sys
import importlib.util
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("sk3", "results/factory_runs/1218-022506_find_particles_D/loop2/find_particles/try3/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
with twin(slot=33) as port:
    m = sk.connect(port)
    for seed in [int(a) for a in sys.argv[1:]]:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, **params)
        print(seed, params, sk.check(m, "find_particles", params, truth, res), res["seconds"])
