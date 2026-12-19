"""Dev: raster_count right after another task's setup (bench order: ... center_c2_aperture, find_particles, raster)."""
import importlib.util, sys
from tw import *
spec = importlib.util.spec_from_file_location("rc", "skills/raster_count.py"); rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
m = connect()
for seed in [int(x) for x in sys.argv[1].split(",")]:
    bench.prepare(m, "center_c2_aperture", seed)            # randomized column: height, aperture, ...
    params, truth = bench.prepare(m, "raster_count", seed)
    mt = metrics(m); z0, d0 = mt["eucentricZ_um"], mt["defocus_nm"]
    t = time.time(); out = rc.run(m, **params); dt = time.time() - t
    ok, det = bench.check(m, "raster_count", params, truth, out)
    print(json.dumps(dict(task="raster_count", seed=seed, after="c2 randomize", start_z_um=z0, start_df_nm=d0, ok=bool(ok),
                          seconds=round(dt, 1), check=det, out={k: v for k, v in out.items() if k != "tiles"}), default=float), flush=True)
