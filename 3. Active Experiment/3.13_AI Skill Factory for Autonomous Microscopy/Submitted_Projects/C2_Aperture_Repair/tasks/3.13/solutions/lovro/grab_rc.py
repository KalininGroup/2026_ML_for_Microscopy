import importlib.util, sys
from tw import *
from tem_twin3 import multiscale as ms
spec = importlib.util.spec_from_file_location("eu", "skills/eucentric_height.py"); eu = importlib.util.module_from_spec(spec); spec.loader.exec_module(eu)
m = connect(); S = ms.build("Au_on_holey_carbon")
for seed in [int(s) for s in sys.argv[1].split(",")]:
    params, truth = bench.prepare(m, "raster_count", seed)
    x0, y0, x1, y1 = params["region_nm"]
    m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2 * 1e-9, y=(y0 + y1) / 2 * 1e-9))
    eu._set_mag(m, 21500); eu._illuminate(m)
    ob = m.optics.aperture_mechanisms.objective
    if str(ob.insertion_state) != "Inserted": ob.insert()
    f = m.optics.focusing.tem; df0 = f.defocus; f.defocus = df0 - 3e-6
    im, px = eu._shot(m, int(sys.argv[2]) if len(sys.argv) > 2 else 4096, 2.0)
    f.defocus = df0
    last = json.loads(bench._cfg(m).get_value("twin.mtruth"))["last"]
    c, fld = last["centre_nm"], last["field_nm"]
    ps = S.truth(c[0] - fld / 2, c[1] - fld / 2, c[0] + fld / 2, c[1] + fld / 2).get("particles") or []
    np.savez_compressed(f"scratch/rc_{seed}.npz", im=im.astype(np.float32), px=px, centre=c, field=fld,
                        P=np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"]] for p in ps]),
                        n_region=len(bench._particles("Au_on_holey_carbon", *params["region_nm"])), region=params["region_nm"],
                        stage=[m.specimen.stage.position.x * 1e9, m.specimen.stage.position.y * 1e9])
    print(seed, "particles in view", len(ps), "in region", len(bench._particles("Au_on_holey_carbon", *params["region_nm"])), "centre", np.round(c), "field", round(fld), flush=True)
