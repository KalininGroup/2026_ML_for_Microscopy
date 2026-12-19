"""Dev: find_particles frames + truth (needs the calibration-off twin: TWIN_PORT=7534)."""
import importlib.util, sys
from tw import *
from tem_twin3 import multiscale as ms
spec = importlib.util.spec_from_file_location("rc", "skills/raster_count.py"); rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
m = connect(); S = ms.build("MgO_Au_ZnO_powder")
seed, mag, n = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
params, truth = bench.prepare(m, "find_particles", seed)
print("params", params, "start", truth)
rc._set_mag(m, mag); rc._illuminate(m)
im, px = rc._shot(m, n, 1.0)
last = json.loads(bench._cfg(m).get_value("twin.mtruth"))["last"]
c, fld = last["centre_nm"], last["field_nm"]
ps = S.truth(c[0] - fld / 2, c[1] - fld / 2, c[0] + fld / 2, c[1] + fld / 2).get("particles") or []
print("view centre", np.round(c), "stage", np.round(truth["centre_nm"]), "field", round(fld), "px nm", px * 1e9, "particles", len(ps))
print("example particle", ps[0] if ps else None)
np.savez_compressed(f"scratch/fp_{seed}_{int(mag)}.npz", im=im.astype(np.float32), px=px, centre=c, field=fld, params=json.dumps(params),
                    P=json.dumps(ps), stage=truth["centre_nm"])
