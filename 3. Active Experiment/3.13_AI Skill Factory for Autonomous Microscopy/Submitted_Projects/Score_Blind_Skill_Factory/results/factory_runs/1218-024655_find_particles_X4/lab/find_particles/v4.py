"""Run loop4/try1 skill on two seeds (slot 19): check it runs, restores the state and what F1 it gets."""
import importlib.util
import json
import sys
import time

from factory.twin import twin, bench

R = "results/factory_runs/1218-024655_find_particles_X4/"
spec = importlib.util.spec_from_file_location("t1", R + "loop4/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seeds = [int(a) for a in sys.argv[1].split(",")]
sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        before = sk.metrics(m)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        after = sk.metrics(m)
        print(seed, params, ok, round(dt, 1), det, flush=True)
        print("  defocus before/after", before["defocus_nm"], after["defocus_nm"],
              "notes", out.get("notes"), "restored", out.get("restored"), "images", out.get("n_images"),
              "step", out.get("tile_step_nm"), "fov", out.get("field_of_view_nm"),
              "focus", out.get("focus_vertex_um_rel_start"), out.get("focus_bracketed"),
              "ndet", out.get("n_detected"), "links", out.get("links"), flush=True)
