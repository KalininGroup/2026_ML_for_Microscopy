import importlib.util, sys
from tw import *
from tem_twin3 import multiscale as ms
spec = importlib.util.spec_from_file_location("rc", "skills/raster_count.py"); rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
m = connect(); S = ms.build("Au_on_holey_carbon"); f = m.optics.focusing.tem
for seed in [int(s) for s in sys.argv[1].split(",")]:
    params, truth = bench.prepare(m, "raster_count", seed)
    x0, y0, x1, y1 = params["region_nm"]
    m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2 * 1e-9, y=(y0 + y1) / 2 * 1e-9))
    foc = rc._focus(m); rc._set_mag(m, 21500); rc._illuminate(m); f.defocus = foc - 3e-6
    im, px = rc._shot(m, 4096, 2.0); f.defocus = foc
    last = json.loads(bench._cfg(m).get_value("twin.mtruth"))["last"]
    c, fld = last["centre_nm"], last["field_nm"]
    ps = S.truth(c[0] - fld / 2, c[1] - fld / 2, c[0] + fld / 2, c[1] + fld / 2).get("particles") or []
    np.savez_compressed(f"scratch/rc2_{seed}.npz", im=im.astype(np.float32), px=px, centre=c, field=fld,
                        P=np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"]] for p in ps]),
                        n_region=len(bench._particles("Au_on_holey_carbon", *params["region_nm"])))
    print(seed, "in view", len(ps), "dfEff", metrics(m)["defocus_nm"], flush=True)
