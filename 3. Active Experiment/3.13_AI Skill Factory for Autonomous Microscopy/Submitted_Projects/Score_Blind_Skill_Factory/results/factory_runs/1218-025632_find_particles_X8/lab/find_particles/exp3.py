import json, math, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()


def setmag(m, mag):
    vals = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(vals, key=lambda v: abs(math.log(v.nominal / mag)))


with twin(slot=37) as port:
    m = sk.connect(port)
    seed = 7
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    f = o.focusing.tem
    o.intensity = 0.75
    ox, oy = truth["offset_nm"]
    cfg = sk._cfg(m)
    for mag in (20000, 50000, 94000, 150000):
        setmag(m, mag)
        for dz in (0, 400):
            d0 = f.defocus
            f.defocus = d0 + dz * 1e-9
            t0 = time.time()
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0)
            dt = time.time() - t0
            a = img.data.astype(float)
            mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
            print("mag", mag, "dz", dz, "true df %.0f" % sk.metrics(m)["defocus_nm"], "px", mt["px_nm"], "field", round(mt["field_nm"]), "lod", mt["lod"], "nobj", len(mt["objects"]),
                  "centre", np.round(mt["centre_nm"], 1), "mean %.0f std/mean %.3f dt %.1f" % (a.mean(), a.std() / a.mean(), dt))
            if mag == 20000 and dz == 0:
                print("objects", json.dumps(mt["objects"])[:800])
                print("keys", list(mt.keys()))
            plt.imsave(LAB + "e3_m%d_dz%d.png" % (mag, dz), a[256:768, 256:768], cmap="gray")
            f.defocus = d0
    # particles in view at 94 kx
    setmag(m, 94000)
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)
    mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
    cx, cy = mt["centre_nm"]
    ps = sk._particles("MgO_Au_ZnO_powder", cx - mt["field_nm"] / 2, cy - mt["field_nm"] / 2, cx + mt["field_nm"] / 2, cy + mt["field_nm"] / 2)
    print("true particles in 94kx field:", len(ps), [(p["population"], round(p["x_nm"]), round(p["y_nm"]), round(float(p["equivalent_diameter_nm"]))) for p in ps][:30], "centre", cx, cy)
    np.save(LAB + "e3_94k.npy", img.data.astype(float))
