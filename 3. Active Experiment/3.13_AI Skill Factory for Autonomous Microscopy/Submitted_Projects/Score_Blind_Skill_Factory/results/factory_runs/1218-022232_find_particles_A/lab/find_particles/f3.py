import json, math, time, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
D = "results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
with twin(slot=23) as port:
    m = sk.connect(port)
    mags = list(m.optics.magnification.available_values)
    params, truth = sk.prepare(m, "find_particles", 403)
    i0 = m.optics.intensity
    m.optics.magnification.value = min(mags, key=lambda v: abs(v.nominal - 8300))
    for f in (0.8, 0.7, 0.6, 0.5, 0.4, 0.3):
        m.optics.intensity = i0 * f
        img = np.asarray(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1).data, float)
        c = img[:20, :20].mean(); mid = img[118:138, 118:138].mean()
        print(f, m.optics.intensity, "corner", round(c), "mid", round(mid))
