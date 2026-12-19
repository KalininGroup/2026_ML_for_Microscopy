"""Final check of try1: F1, state restoration (readbacks), number of images."""
import importlib.util, sys
from factory.twin import twin, bench

SK = "results/factory_runs/1218-024554_find_particles_X1/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("s1", SK)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
seeds = [int(a) for a in sys.argv[1:]]
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        o = m.optics
        before = (o.magnification.value, o.intensity, o.focusing.tem.defocus, sk.metrics(m)["defocus_nm"])
        res = mod.run(m, **params)
        after = (o.magnification.value, o.intensity, o.focusing.tem.defocus, sk.metrics(m)["defocus_nm"])
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print(seed, params, ok, det)
        print("  before", before, "\n  after ", after)
        print("  restored", res.get("restored"), "images", res.get("n_images"), "sec %.1f" % res["seconds"],
              "rot %.2f" % res.get("image_rotation_deg", -1), "tol %.2f" % res.get("size_tolerance_nm", -1), res.get("error"))
