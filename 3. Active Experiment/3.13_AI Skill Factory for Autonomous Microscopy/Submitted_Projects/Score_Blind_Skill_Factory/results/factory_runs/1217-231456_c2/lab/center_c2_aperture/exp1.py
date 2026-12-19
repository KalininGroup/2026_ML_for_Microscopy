import json, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from PIL import Image

OUT = "results/factory_runs/1217-231456_c2/lab/center_c2_aperture/"
sk = bench()


def snap(m, size=512, t=0.2):
    return m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, t)


def info(m):
    im = snap(m)
    d = im.data.astype(float)
    return d, im.metadata.binary_result.pixel_size.x


with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", 7)
    print("metrics", {k: v for k, v in sk.metrics(m).items() if k in ("c2Aperture", "beamShift")})
    C2 = m.optics.aperture_mechanisms.C2
    print("avail", m.optics.aperture_mechanisms.get_available())
    print("pos", C2.position, "state", C2.insertion_state, "enabled", C2.is_enabled)
    print("apertures", C2.apertures, "sel", C2.aperture)
    print("mag", m.optics.magnification.value, "intensity", m.optics.intensity)
    try:
        print("intensity limits", m.optics.intensity_limits)
    except Exception as e:
        print("no limits", e)
    print("mtruth", sk._cfg(m).get_value("twin.mtruth")[:600])
    t0 = time.time()
    for k, I in enumerate([None]):
        d, px = info(m)
        print("img", d.shape, d.mean(), d.std(), "px", px, "t", time.time() - t0)
        Image.fromarray(((d - d.min()) / (np.ptp(d) + 1e-9) * 255).astype(np.uint8)).save(OUT + "e1_start.png")
    # dependence of beam on intensity
    for I in [0.2, 0.4, 0.6, 0.8]:
        try:
            m.optics.intensity = I
        except Exception as e:
            print("set intensity err", e)
        d, px = info(m)
        print("I", I, "actual", m.optics.intensity, "mean", d.mean(), "std", d.std())
        Image.fromarray(((d - d.min()) / (np.ptp(d) + 1e-9) * 255).astype(np.uint8)).save(OUT + "e1_I%.1f.png" % I)
