import numpy as np, sys
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    for seed in (86, 328, 61):
        params, truth = sk.prepare(m, "eucentric_height", seed)
        print(seed, "Z err", sk.metrics(m)["eucentricZ_um"])
        m.optics.intensity = 0.257
        f = m.optics.focusing.tem
        ds = list(range(-18, 19, 2))
        cs = []
        for d in ds:
            f.defocus = d * 1e-6
            a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1).data.astype(float)
            cs.append(a.std() / a.mean())
        print(" ".join("%d:%.4f" % (d, c) for d, c in zip(ds, cs)))
