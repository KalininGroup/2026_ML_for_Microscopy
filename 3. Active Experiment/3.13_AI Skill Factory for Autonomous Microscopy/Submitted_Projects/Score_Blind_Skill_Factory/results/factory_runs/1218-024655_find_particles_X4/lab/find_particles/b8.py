import importlib.util, json
from factory.twin import twin, bench

spec = importlib.util.spec_from_file_location("t2", "<repo>/results/factory_runs/1218-024655_find_particles_X4/loop3/find_particles/try2/skill.py")
t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)
sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 329)
    res = t2.run(m, **params)
    ok, det = sk.check(m, "find_particles", params, truth, res)
    print(ok, det)
    print({k: v for k, v in res.items() if k != "positions_nm"})
