import importlib.util, time
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("s", "results/factory_runs/1218-022033_center_c2_aperture_A/loop1/center_c2_aperture/try1/skill.py")
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
for seed in (3, 21, 77, 140):
    with twin(slot=11) as port:
        m = sk.connect(port)
        params, truth = sk.prepare(m, "center_c2_aperture", seed)
        t = time.time()
        r = s.run(m)
        print(seed, truth, sk.metrics(m)["c2Aperture"], round(time.time() - t, 1), r["status"], r["n_images"], r.get("residual_px"))
