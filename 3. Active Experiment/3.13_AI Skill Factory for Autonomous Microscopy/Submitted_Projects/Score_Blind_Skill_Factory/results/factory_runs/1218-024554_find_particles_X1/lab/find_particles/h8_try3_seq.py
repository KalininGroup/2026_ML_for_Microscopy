"""g7: run try2 on seeds in sequence in ONE twin session (as the loop does) and score it."""
import sys, importlib.util
from factory.twin import twin, bench

spec = importlib.util.spec_from_file_location("s2", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try3/skill.py")
s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
sk = bench()
seeds = [int(a) for a in sys.argv[1:]]
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = s2.run(m, **params)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print("seed", seed, params, ok, det, "sec %.1f" % res["seconds"], "n_img", res["n_images"])
        print("   rot", res["image_axis_angle_deg"], "linked", res["tiles_linked"], "dropped", res["pairs_dropped_as_outliers"],
              "rms px", res["registration_rms_px"], "e", res["fringe_inflation_nm"], res["inflation_source"], "rod_infl", res.get("rod_width_inflation_nm"), res.get("rod_pairs"), "notes", res["notes"])
