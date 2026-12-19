import sys, importlib.util, pickle
from factory.twin import twin, bench
sk = bench()
seed = int(sys.argv[1])
spec = importlib.util.spec_from_file_location("s", "results/factory_runs/1218-022526_find_particles_E/loop2/find_particles/try0/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
with twin(slot=35) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, type(truth), str(truth)[:600])
    res = mod.run(m, debug=True, **{k: tuple(v) for k, v in params.items() if k in ("size_nm", "aspect")})
    print(sk.metrics(m))
    res.pop("tiles", None)
    pickle.dump((params, truth, res), open("results/factory_runs/1218-022526_find_particles_E/lab/find_particles/e1_%d.pkl" % seed, "wb"))
    print(len(res["positions_nm"]), res["n_detected"])
