"""Experiment 2: run the new try2 skill on given seeds (slot 25) and print the check + edge log."""
import importlib.util
import json
import sys

from factory.twin import twin, bench

SK = "results/factory_runs/1218-030747_find_particles_X9/loop2/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("new_skill", SK)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [28, 199]
with twin(slot=25) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        out = mod.run(m, **params)
        ok, det = sk.check(m, "find_particles", params, truth, out)
        lg = out["log"]
        print(seed, params, ok, det, out["status"], lg["seconds"], lg["images"])
        print(json.dumps({k: lg.get(k) for k in ("edge_detector", "n_edge_added", "n_raw_detections", "median_deq_nm", "detections_per_tile")}))
