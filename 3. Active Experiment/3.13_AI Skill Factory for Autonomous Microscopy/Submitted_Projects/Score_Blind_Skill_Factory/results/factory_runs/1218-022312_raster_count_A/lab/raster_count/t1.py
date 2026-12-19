import importlib.util, time
from factory.twin import twin, bench
sk = bench()
import mlm3.skills as S
spec = importlib.util.spec_from_file_location("s", "<repo>/results/factory_runs/1218-022312_raster_count_A/loop1/raster_count/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
with twin(slot=27) as port:
    m = sk.connect(port)
    for seed in (5, 6):
        params, truth = S.prepare(m, "raster_count", seed)
        t = time.time(); out = mod.run(m, **params)
        print(seed, round(time.time() - t, 1), out, S.check(m, "raster_count", params, truth, out))
