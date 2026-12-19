import sys, time, importlib.util
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("s", "results/factory_runs/1218-021119_sdkcheck/loop1/center_c2_aperture/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
DI=float(sys.argv[1]); A0=float(sys.argv[2]); sys.argv[1:3]=[]
with twin(slot=41) as port:
    m = sk.connect(port)
    for seed in [int(x) for x in sys.argv[1:]]:
        params, truth = sk.prepare(m, "center_c2_aperture", seed)
        t = time.time()
        r = mod.run(m, d_intensity=DI, i1_offset=A0)
        ok, d = sk.check(m, "center_c2_aperture", params, truth, r)
        print(seed, ok, d, round(time.time() - t, 1), r)
