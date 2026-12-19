import numpy as np, time
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
def img(m, n=512, t=0.5):
    i = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return i.data.astype(float), i.metadata.binary_result.pixel_size.x
def cen(a):
    a = a - np.median(a)
    th = a.max() * 0.5 if a.max() > 0 else 0
    w = (a > th)
    ys, xs = np.nonzero(w)
    return xs.mean(), ys.mean(), w.sum()
with twin(slot=11) as port:
    m = sk.connect(port)
    sk.prepare(m, "center_c2_aperture", 7)
    ap = m.optics.aperture_mechanisms.C2
    print("pos", ap.position, ap.insertion_state, "int", m.optics.intensity, m.optics.magnification.value)
    print(sk.metrics(m)["c2Aperture"])
    for I in (0.3, 0.457138, 0.6):
        m.optics.intensity = I
        a, px = img(m)
        print(I, px, a.min(), a.max(), cen(a))
    m.optics.intensity = 0.457138
    p0 = ap.position
    for dx in (0, 2e-6, 4e-6):
        ap.position = Point(p0.x + dx, p0.y)
        print("dx", dx, sk.metrics(m)["c2Aperture"], ap.position)
        for I in (0.3, 0.6):
            m.optics.intensity = I
            a, px = img(m)
            print("  ", I, cen(a))
