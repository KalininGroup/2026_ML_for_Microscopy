"""L3 exp 3: find a seed with size 10-30 and rods (aspect 3-50), run the try1 skill there and grade it."""
import json, sys, time, importlib.util
import numpy as np
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench
LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk4", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try1/skill.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
sk = bench()
with twin(slot=31) as port:
    m = sk.connect(port)
    chosen = None
    for seed in range(3, 60):
        params, truth = sk.prepare(m, "find_particles", seed)
        if params["size_nm"][0] == 10.0 and params["aspect"][0] == 3.0:
            chosen = seed
            break
    print("chosen seed", chosen, params)
    t = time.time()
    res = S.run(m, **params)
    dt = time.time() - t
    ok, det = sk.check(m, "find_particles", params, truth, res)
    print("=== seed", chosen, "ok", ok, det, "seconds %.1f" % dt)
    for k, v in res.items():
        if k in ("positions_nm", "selected_d_asp_z", "G_matrix_start_mag", "G_matrix_tile_mag", "note"):
            continue
        print("  ", k, v)
    print("   selected d/asp/z first 12", res.get("selected_d_asp_z", [])[:12])
    json.dump(dict(res=res, det=det, params=params), open(LAB + "l3e2_seed%d.json" % chosen, "w"), default=float)
