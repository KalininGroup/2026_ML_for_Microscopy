import sys, importlib.util
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("s", "<repo>/results/factory_runs/1218-022312_raster_count_A/loop1/raster_count/try3/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
with twin(slot=27) as port:
    m = sk.connect(port)
    for seed in [int(a) for a in sys.argv[1:]]:
        params, truth = sk.prepare(m, "raster_count", seed)
        r = mod.run(m, **params)
        ok, det = sk.check(m, "raster_count", params, truth, r)
        print(seed, ok, det, r.get("images"), r.get("defocus_scan_um"), r.get("error"))
