import sys, importlib.util
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("s", "results/factory_runs/1218-022033_center_c2_aperture_A/loop1/center_c2_aperture/try3/skill.py")
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in (167, 23, 88):
        params, truth = sk.prepare(m, "center_c2_aperture", seed)
        info = s.run(m)
        print(seed, info["status"], info["n_images"], truth, sk.metrics(m)["c2Aperture"], info.get("residual_wide_px"))
