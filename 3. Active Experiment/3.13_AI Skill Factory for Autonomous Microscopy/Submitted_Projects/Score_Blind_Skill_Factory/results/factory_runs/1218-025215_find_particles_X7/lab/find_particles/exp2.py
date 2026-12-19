"""Experiment 2: end-to-end run of try1 on one seed, with the grader's check and the defocus before / after."""
import json, sys, importlib.util, time
from factory.twin import twin, bench

sk = bench()
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop4/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skm", SKILL)
skm = importlib.util.module_from_spec(spec); spec.loader.exec_module(skm)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 490
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    d0 = sk.metrics(m)["defocus_nm"]
    t0 = time.time()
    res = skm.run(m, **params)
    dt = time.time() - t0
    ok, det = sk.check(m, "find_particles", params, truth, res)
    d1 = sk.metrics(m)["defocus_nm"]
    print("seed", seed, params, "ok", ok, det, "sec %.1f" % dt, "defocus %.3f -> %.3f" % (d0, d1))
    print({k: v for k, v in res.items() if k not in ("positions_nm", "noise_sigma", "axis_calibration_z")})
