import numpy as np, sys
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    for seed in (86, 328):
        params, truth = sk.prepare(m, "eucentric_height", seed)
        print(seed, sk.metrics(m)["eucentricZ_um"], m.optics.intensity, m.optics.magnification.value)
        m.optics.intensity = 0.257
        f = m.optics.focusing.tem
        for d in range(-16, 17, 4):
            f.defocus = d * 1e-6
            im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.2)
            a = im.data.astype(float)
            gx = np.diff(a, axis=1)
            print(d, round(a.std() / a.mean(), 4), round(float((gx ** 2).mean() / a.mean() ** 2), 6), sk.metrics(m)["defocus_nm"])
