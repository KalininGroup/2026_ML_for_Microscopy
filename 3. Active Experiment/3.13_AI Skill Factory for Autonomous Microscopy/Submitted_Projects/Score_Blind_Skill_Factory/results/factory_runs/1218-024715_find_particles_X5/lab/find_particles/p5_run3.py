"""p5: run loop3/try3 skill on the given seeds (slot 21), print check, time, counts (development only)."""
import json, sys, time, types
from factory.twin import twin, bench

SK = "results/factory_runs/1218-024715_find_particles_X5/loop3/find_particles/try3/skill.py"
mod = types.ModuleType("skill_t3")
exec(compile(open(SK).read(), "skill_t3", "exec"), mod.__dict__)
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
        print("seed", seed, params, "ok", ok, round(dt, 1), det, "n_img", out.get("n_images"), "cov", out.get("coverage_fraction"),
              "failed", out.get("tiles_not_registered"), "error", out.get("error"), flush=True)
        print("  counts", json.dumps(out.get("counts")), flush=True)
        print("  notes", [n for n in out.get("notes", []) if "not used" in n or "added" in n or "dupl" in n], flush=True)
