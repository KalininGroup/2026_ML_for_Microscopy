"""Experiment 3: smoke test of loop6/try1/skill.py on one seed (twin slot 19)."""
import importlib.util
import sys

from factory.twin import twin, bench

SEED = int(sys.argv[1])
spec = importlib.util.spec_from_file_location("skill_l6t1", "results/factory_runs/1218-024655_find_particles_X4/loop6/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", SEED)
    b = sk.metrics(m)
    res = mod.run(m, **params)
    a = sk.metrics(m)
    ok, det = sk.check(m, "find_particles", params, truth, res)
    print(params, ok, det)
    print({k: v for k, v in res.items() if k != "positions_nm"})
    print("defocus before/after", b["defocus_nm"], a["defocus_nm"])
