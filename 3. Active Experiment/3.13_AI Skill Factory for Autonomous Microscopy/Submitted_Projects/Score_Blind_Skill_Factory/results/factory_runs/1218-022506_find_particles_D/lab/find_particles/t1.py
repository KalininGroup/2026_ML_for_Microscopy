import importlib.util
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("s", "<repo>/results/factory_runs/1218-022506_find_particles_D/loop3/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
with twin(slot=33) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 282)
    b = sk.metrics(m)
    r = mod.run(m, **params)
    a = sk.metrics(m)
    print(params, r["restored"], r.get("error"), len(r["positions_nm"]))
    print(b["defocus_nm"], a["defocus_nm"])
