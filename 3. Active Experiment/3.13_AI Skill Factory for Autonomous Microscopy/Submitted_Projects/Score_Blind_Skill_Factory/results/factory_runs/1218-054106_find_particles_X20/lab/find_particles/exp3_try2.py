"""Experiment 3: run the try2 skill on the low-coverage seeds and print check + fill-tile log."""
import importlib.util
import json
import sys
import time

from factory.twin import twin, bench

SKILL = "<repo>/results/factory_runs/1218-054106_find_particles_X20/loop1/find_particles/try2/skill.py"
seeds = [int(s) for s in sys.argv[1:]] or [60, 133, 153]
spec = importlib.util.spec_from_file_location("skill_try2", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
with twin(slot=29) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        res = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print(seed, params, "ok" if ok else "FAIL", det, round(dt, 1), flush=True)
        print("   images", res.get("n_images"), "coverage", res.get("coverage"), "fill", json.dumps(res.get("fill_tiles")),
              "notes", res.get("notes"), "a_pop", res.get("rod_aspect_population"), "links", res.get("links"),
              "tiles", res.get("n_tiles"), res.get("n_tiles_used"), flush=True)
        print("   step ratios x", res.get("stage_step_ratio_x"), "y", res.get("stage_step_ratio_y"), flush=True)
