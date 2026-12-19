import numpy as np
from scipy.ndimage import gaussian_filter
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    sk.prepare(m, "eucentric_height", 86)
    f = m.optics.focusing.tem
    ds = list(np.arange(-18.0, 18.1, 3.0))
    for I in (0.457, 0.257):
        m.optics.intensity = I
        r1, r2 = [], []
        for d in ds:
            f.defocus = d * 1e-6
            a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1).data.astype(float)
            h = a - gaussian_filter(a, 6)
            r1.append(h.std() / a.mean())
            h2 = gaussian_filter(a, 1) - gaussian_filter(a, 6)
            r2.append(h2.std() / a.mean())
        print(I, "hp", " ".join("%.0f:%.4f" % (d, c) for d, c in zip(ds, r1)))
        print(I, "bp", " ".join("%.0f:%.4f" % (d, c) for d, c in zip(ds, r2)))
