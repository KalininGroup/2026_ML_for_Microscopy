import json, math, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()


def setmag(m, mag):
    vals = list(m.optics.magnification.available_values)
    v = min(vals, key=lambda v: abs(math.log(v.nominal / mag)))
    m.optics.magnification.value = v
    return v


def grab(m, n, e):
    t0 = time.time()
    try:
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, e)
    except Exception as ex:
        print("grab fail", n, repr(ex)[:200])
        return None, 0, 0
    return img.data.astype(float), time.time() - t0, float(img.metadata.binary_result.pixel_size.x) * 1e9


with twin(slot=37) as port:
    m = sk.connect(port)
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    sizes = [int(s) for s in sys.argv[2].split(",")]
    magw = float(sys.argv[3])
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params, "truth", truth)
    o = m.optics
    cfg = sk._cfg(m)
    v = setmag(m, magw)
    print("mag", v.nominal, getattr(v, "calibrated", None))
    o.intensity = 0.72
    for n in sizes:
        e = 0.5
        a, dt, px = grab(m, n, e)
        if a is None:
            continue
        mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
        print("n", n, "exp", e, "shape", a.shape, "dt %.1f s" % dt, "px %.3f" % px, "mean %.1f std/mean %.4f" % (a.mean(), a.std() / a.mean()),
              "mt px", mt["px_nm"], "field", mt["field_nm"], "lod", mt["lod"])
        print("objects type", type(mt["objects"]), str(mt["objects"])[:500])
        np.save(LAB + "t2e1_%d_%d.npy" % (n, magw), a.astype(np.float32))
