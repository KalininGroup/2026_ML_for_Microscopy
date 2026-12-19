import importlib.util, time
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("s", "results/factory_runs/1218-022112_eucentric_height_A/loop1/eucentric_height/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
with twin(slot=15) as port:
    m = sk.connect(port)
    for seed in (86, 328, 61, 5, 17):
        sk.prepare(m, "eucentric_height", seed)
        b = sk.metrics(m)["eucentricZ_um"]
        t = time.time()
        r = mod.run(m)
        print(seed, round(b, 2), "->", round(sk.metrics(m)["eucentricZ_um"], 2), round(time.time() - t, 1), r)
