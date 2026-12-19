"""Experiment 8: score try2 on three thin-rod (40-120 nm, aspect 3-50) seeds."""
import importlib.util
import numpy as np
from factory.twin import twin, bench

spec = importlib.util.spec_from_file_location("t2", "results/factory_runs/1218-054043_find_particles_X19/loop1/find_particles/try2/skill.py")
t2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t2)


def qparams(seed):
    rng = np.random.default_rng(seed)
    rng.uniform(-2e-6, 2e-6); rng.uniform(-2e-6, 2e-6)
    lo = float(rng.choice([10, 20, 40])); asp = [1.0, 1.6] if rng.uniform() < 0.5 else [3.0, 50.0]
    return [lo, lo * 3], asp

third = [s for s in range(1, 200) if qparams(s) == ([40.0, 120.0], [3.0, 50.0]) and s not in (56, 20)][:1]
SEEDS = [56, 20] + third
print("seeds", SEEDS)
sk = bench()
with twin(slot=21) as port:
    m = sk.connect(port)
    for SEED in SEEDS:
        params, truth = sk.prepare(m, "find_particles", SEED)
        res = t2.run(m, **params)
        ok, chk = sk.check(m, "find_particles", params, truth, res)
        print("SEED", SEED, ok, chk, "images", res["n_images"], "s %.1f" % res["seconds"], "cov %.3f" % res["coverage"],
              res["rod_width_method"], res["rod_mask_erosion_nm"], res["rods_used_for_erosion"], res["notes"])
