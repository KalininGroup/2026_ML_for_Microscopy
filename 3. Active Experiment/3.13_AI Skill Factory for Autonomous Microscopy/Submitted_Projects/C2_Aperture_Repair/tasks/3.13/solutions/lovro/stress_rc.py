"""Dev: raster_count from a bad focus start (as left by an earlier task)."""
import importlib.util, sys
from tw import *
spec = importlib.util.spec_from_file_location("rc", "skills/raster_count.py"); rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
m = connect(); f = m.optics.focusing.tem
for seed, off_um in zip([int(x) for x in sys.argv[1].split(",")], [float(x) for x in sys.argv[2].split(",")]):
    params, truth = bench.prepare(m, "raster_count", seed)
    df0 = metrics(m)["defocus_nm"]; f.defocus = f.defocus + (off_um * 1e3 - df0) * 1e-9
    t = time.time(); out = rc.run(m, **params); dt = time.time() - t
    ok, det = bench.check(m, "raster_count", params, truth, out)
    print(json.dumps(dict(task="raster_count", seed=seed, start_df_um=off_um, ok=bool(ok), seconds=round(dt, 1), check=det,
                          out={k: v for k, v in out.items() if k != "tiles"}), default=float), flush=True)
