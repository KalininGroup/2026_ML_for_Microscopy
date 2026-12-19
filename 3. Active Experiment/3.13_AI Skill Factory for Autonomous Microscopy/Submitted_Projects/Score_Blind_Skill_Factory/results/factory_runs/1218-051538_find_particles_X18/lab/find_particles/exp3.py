"""Experiment 3: new skill (try1) on the first three seeds of the loop order (same twin history as in the loop)."""
import importlib.util
import sys

from factory.twin import twin, bench

SK = "<repo>/results/factory_runs/1218-051538_find_particles_X18/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("skill1", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
order = [int(a) for a in sys.argv[1:]] or [97, 37, 33]
with twin(slot=17) as port:
    m = sk.connect(port)
    for seed in order:
        params, truth = sk.prepare(m, "find_particles", seed)
        res = mod.run(m, **params)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print(seed, params, ok, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in det.items()}, flush=True)
        print("   sec %.1f imgs %s extra %s cov %.3f (before %.3f) pairs %s dropped %s resid %.2f rot %.3f notes %s err %s" % (
            res.get("seconds", -1), res.get("n_images"), res.get("n_extra_tiles"), res.get("coverage", -1),
            res.get("coverage_before_extra") or -1, res.get("pairs_accepted"), res.get("pairs_dropped"),
            res.get("placement_resid_px") or -1, res.get("axes_rotation_deg", -1), res.get("notes"), res.get("error")), flush=True)
