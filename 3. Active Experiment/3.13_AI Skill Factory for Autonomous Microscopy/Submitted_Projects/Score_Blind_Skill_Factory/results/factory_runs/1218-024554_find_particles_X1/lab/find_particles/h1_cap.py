"""h1: run try2 on seeds (debug), capture all prepped tiles + near-focus reference, then take an extra through-focus
series of the start tile (4 s, 1024 px) and save everything with the truth for offline sizing analysis."""
import sys, pickle, importlib.util
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "results/factory_runs/1218-024554_find_particles_X1/lab/find_particles/"
spec = importlib.util.spec_from_file_location("s2", "results/factory_runs/1218-024554_find_particles_X1/loop3/find_particles/try2/skill.py")
s2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(s2)
sk = bench()
seeds = [int(a) for a in sys.argv[1:]]
PREPS = []
INT = []
orig_prep = s2._prep
def prep_log(d):
    x = orig_prep(d)
    PREPS.append(x.astype(np.float32))
    return x
s2._prep = prep_log
with twin(slot=11) as port:
    m = sk.connect(port)
    orig_grab = s2._grab
    def grab_log(mm, n, exp):
        INT.append(float(mm.optics.intensity))
        return orig_grab(mm, n, exp)
    s2._grab = grab_log
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        ox, oy = truth["offset_nm"]; cx, cy = truth["centre_nm"]
        ps = sk._particles("MgO_Au_ZnO_powder", cx + ox - 3000, cy + oy - 3000, cx + ox + 3000, cy + oy + 3000)
        del PREPS[:]; del INT[:]
        f0 = float(m.optics.focusing.tem.defocus)
        res = s2.run(m, debug=True, **params)
        ok, det = sk.check(m, "find_particles", params, truth, res)
        print("seed", seed, params, ok, det, "e", res["fringe_inflation_nm"], "focus", res["focus_offset_um"], flush=True)
        tdf0 = sk.metrics(m)["defocus_nm"]
        # extra series at the start tile
        m.optics.intensity = INT[-1]
        series = {}
        tdf = {}
        for off in (-0.3, -0.6, -1.0, -1.5, -2.0, -3.0):
            m.optics.focusing.tem.defocus = f0 + (res["focus_offset_um"] + off) * 1e-6
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 4.0)
            series[off] = np.asarray(im.data, float).astype(np.float32)
            tdf[off] = sk.metrics(m)["defocus_nm"]
        m.optics.focusing.tem.defocus = f0
        T = [dict(x=p["x_nm"] - ox, y=p["y_nm"] - oy, eqd=float(p["equivalent_diameter_nm"]), shape=p["shape"],
                  mat=p["material"], size=dict(p["size_nm"]), pop=p["population"]) for p in ps]
        pickle.dump(dict(seed=seed, params=params, check=det, preps=list(PREPS), res={k: v for k, v in res.items() if k != "tiles"},
                         tile_ij=[t[0] for t in res["tiles"]], series=series, true_df=tdf, true_df_start=tdf0, T=T, ox=ox, oy=oy),
                    open(LAB + "h1_%d.pkl" % seed, "wb"))
        print("  saved; true defocus of series", {k: round(v, 1) for k, v in tdf.items()}, flush=True)
