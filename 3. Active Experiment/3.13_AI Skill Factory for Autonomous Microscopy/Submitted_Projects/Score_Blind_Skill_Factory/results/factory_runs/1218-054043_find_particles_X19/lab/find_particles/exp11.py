"""Exp 11 (dev only): try1 closed-loop raster on seeds with poor coverage in try0."""
import importlib.util, sys
from factory.twin import twin, bench

P1 = "results/factory_runs/1218-054043_find_particles_X19/loop2/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk1", P1)
sk1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(sk1)
sk = bench()
SEEDS = [int(a) for a in sys.argv[1:]] or [26, 315, 151]
with twin(slot=21) as port:
    m = sk.connect(port)
    for SEED in SEEDS:
        params, truth = sk.prepare(m, "find_particles", SEED)
        res = sk1.run(m, **params)
        ok, chk = sk.check(m, "find_particles", params, truth, res)
        print("SEED", SEED, params, ok, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in chk.items()})
        print("   cov %.3f extra %s images %s sec %.1f links %s/%s" % (
            res.get("coverage", -1), res.get("n_filling_tiles"), res.get("n_images"), res.get("seconds", -1),
            res.get("links"), res.get("links_found")))
        print("   live ratios", res.get("live_step_ratios"), "ratio x", res.get("stage_step_ratio_x"), "y", res.get("stage_step_ratio_y"))
        print("   notes", res.get("notes"), "rot", round(res.get("axes_rotation_deg", 0), 3), "err", res.get("error"))
