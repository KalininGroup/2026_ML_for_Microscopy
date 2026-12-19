import importlib.util
import json
import sys
import time

from factory.twin import twin, bench

base = "<repo>/results/factory_runs/1218-025632_find_particles_X8/"
path = sys.argv[1] if len(sys.argv) > 1 else base + "loop4/find_particles/try3/skill.py"
seeds = [int(s) for s in sys.argv[2:]] or [413, 423]
spec = importlib.util.spec_from_file_location("sk_under_test", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

sk = bench()
with twin(slot=37) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        t0 = time.time()
        out = mod.run(m, **params)
        dt = time.time() - t0
        ok, det = sk.check(m, "find_particles", params, truth, out)
        d = out.get("detector", {})
        print(json.dumps({"seed": seed, "params": params, "ok": bool(ok), "sec": round(dt, 1), "check": det,
                          "frame": out.get("frame"), "px": out.get("px_nm"), "mad": out.get("noise_mad"),
                          "mean_counts": out.get("mean_counts"), "null": d.get("null_table"),
                          "hi_sig": d.get("hi_sig"), "depth_cut": d.get("depth_cut"),
                          "shape_cut": d.get("shape_cut"), "cut_counts": d.get("cut_counts"),
                          "nall": out.get("objects_all_classes"), "nwant": out.get("n_wanted_class"),
                          "n_found": out.get("n_found"), "images": out.get("images"), "notes": out.get("notes"),
                          "restore": out.get("restore")}, default=float), flush=True)
