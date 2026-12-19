import json, time, math
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from PIL import Image

LAB = "results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/"
sk = bench()


def save(a, name):
    a = a.astype(float)
    lo, hi = np.percentile(a, [0.5, 99.5])
    a = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    Image.fromarray((a * 255).astype(np.uint8)).save(LAB + name)


with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 7)
    o = m.optics
    print("intensity", o.intensity, "spot", o.spot_size_index)
    try:
        print("intensity limits", o.intensity_limits)
    except Exception as e:
        print("no limits", e)
    for iv in [0.2, 0.3, 0.4, 0.457138, 0.5, 0.55, 0.6, 0.7, 0.8]:
        o.intensity = iv
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.05)
        a = img.data.astype(float)
        dt = time.time() - t0
        thr = 0.5 * np.percentile(a, 99)
        frac = (a > thr).mean()
        print("I=%.3f readback=%.4f mean=%.1f p99=%.1f frac>half=%.3f diam_nm=%.0f  corners=%.1f  centre=%.1f  dt=%.2f" % (
            iv, o.intensity, a.mean(), np.percentile(a, 99), frac,
            2 * math.sqrt(frac * 3006.5 ** 2 / math.pi), a[:20, :20].mean(), a[118:138, 118:138].mean(), dt))
        save(a, "int_%.3f.png" % iv)
