"""exp2: run the try1 skill on given seeds; print the grader's F1 and key return values."""
import importlib.util
import sys

from factory.twin import twin, bench

SK = "<repo>/results/factory_runs/1218-024554_find_particles_X1/loop5/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill_try1", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        out = mod.run(m, **params)
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print(seed, params, ok, det, "t=%.1f" % out["seconds"], "n_img", out["n_images"], "ring-sized", out.get("n_blobs_sized_by_outline_moment"),
              "e", out.get("fringe_inflation_nm"), "rms_px", out.get("registration_rms_px"), flush=True)
