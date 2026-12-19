import importlib.util, json, sys, time
import numpy as np
from factory.twin import twin, bench

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
SK = "results/factory_runs/1218-024715_find_particles_X5/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_fp", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]]
with twin(slot=21) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        print("seed", seed, "ok", ok, round(dt, 1), det)
        for k in ("n_images", "orientation_source", "orientation_angle_deg", "coarse_stage_angle_deg", "coverage_fraction", "tiles_not_registered",
                  "footprint_floor_nm", "stage_scale_vs_image", "error", "restore_stage_error"):
            print("  ", k, out.get(k))
        print("  probe", json.dumps(out.get("tilt_probe"), default=float)[:700])
        print("  z", {k: round(v, 1) for k, v in out.get("tile_registration_z", {}).items()})
        print("  shifts", {k: [round(a) for a in v] for k, v in out.get("tile_shifts_px", {}).items()})
        for n_ in out.get("notes", []):
            print("  note:", n_)
