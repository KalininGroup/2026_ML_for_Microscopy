"""L3 exp 2: run the try1 skill on given seeds and grade it (development only)."""
import json, sys, time, importlib.util
import numpy as np
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench

LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk4", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [204]
with twin(slot=31) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        before = sk.metrics(m)
        t = time.time()
        res = S.run(m, **params)
        dt = time.time() - t
        ok, det = sk.check(m, "find_particles", params, truth, res)
        after = sk.metrics(m)
        print("=== seed", seed, "params", params, "ok", ok, det, "seconds %.1f" % dt)
        for k, v in res.items():
            if k in ("positions_nm", "selected_d_asp_z", "G_matrix_start_mag", "G_matrix_tile_mag", "note"):
                continue
            print("  ", k, v)
        print("   selected d/asp/z first 12", res.get("selected_d_asp_z", [])[:12])
        print("   defocus before/after", before["defocus_nm"], after["defocus_nm"])
        json.dump(dict(res=res, det=det, params=params), open(LAB + "l3e2_seed%d.json" % seed, "w"), default=float)
