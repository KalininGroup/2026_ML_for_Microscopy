"""Experiment 3: run the new skill (try1) on two seeds, report time, images, F1, restored state."""
import sys, time, importlib.util
from factory.twin import twin, bench

SK = "results/factory_runs/1218-044658_find_particles_X15/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk1", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seeds = [int(a) for a in sys.argv[1:]] or [181, 283]
with twin(slot=23) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        before = sk.metrics(m)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        after = sk.metrics(m)
        print("seed", seed, params, "%.1fs" % dt, "ok", ok, det)
        print("  images", out.get("n_images"), "links", out.get("links"), "cov %.3f" % out.get("coverage", -1),
              "f0", out.get("focus_offset_um"), "notes", out.get("notes"), "rot", out.get("axes_rotation_deg"))
        print("  ratios", out.get("stage_step_ratio_x"), out.get("stage_step_ratio_y"))
        print("  defocus_nm %.3f -> %.3f" % (before["defocus_nm"], after["defocus_nm"]))
