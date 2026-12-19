import json, math, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()


def grab(m, n, e):
    t0 = time.time()
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, e)
    return img.data.astype(float), time.time() - t0


with twin(slot=37) as port:
    m = sk.connect(port)
    seed = 7
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    f = o.focusing.tem
    print("true defocus at start", sk.metrics(m)["defocus_nm"])
    i0 = o.intensity
    for it in (0.457138, 0.55, 0.65, 0.75, 0.85):
        o.intensity = it
        a, dt = grab(m, 512, 0.5)
        lit = a > 0.3 * np.percentile(a, 99)
        print("int %.3f mean %.0f p50 %.0f p99 %.0f lit frac %.2f  min %.0f  dt %.2f" % (it, a.mean(), np.median(a), np.percentile(a, 99), lit.mean(), a.min(), dt))
        plt.imsave(LAB + "e2_int%.2f.png" % it, a, cmap="gray")
    # choose a spread: take 0.85 and a few focus values
    o.intensity = 0.75
    d0 = f.defocus
    ox, oy = truth["offset_nm"]
    cx, cy = truth["centre_nm"]
    cx, cy = cx + ox, cy + oy
    ps = sk._particles("MgO_Au_ZnO_powder", cx - 3000, cy - 3000, cx + 3000, cy + 3000)
    mt0 = None
    for dz in (0, -800, -400, 0, 400, 800):   # relative step of lens defocus in nm
        f.defocus = d0 + dz * 1e-9
        tdf = sk.metrics(m)["defocus_nm"]
        a, dt = grab(m, 1024, 1.0)
        mt = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
        print("lens dz %d true defocus %.0f mean %.0f std/mean %.3f dt %.2f" % (dz, tdf, a.mean(), a.std() / a.mean(), dt), mt["centre_nm"], mt["field_nm"])
        plt.imsave(LAB + "e2_df%d.png" % dz, a[256:768, 256:768], cmap="gray")
        if dz == 0:
            np.save(LAB + "e2_a.npy", a)
    f.defocus = d0
    o.intensity = i0
