import numpy as np, sys
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point
sk = bench()
def img(m, n=256, t=0.2):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x
def cen(a):
    b = a > (a.min() + 0.5*(a.max()-a.min()))
    ys, xs = np.nonzero(b)
    return xs.mean()/a.shape[1], ys.mean()/a.shape[0], b.mean()
with twin(slot=41) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", int(sys.argv[1]))
    print(truth, sk.metrics(m))
    ap = m.optics.aperture_mechanisms.C2
    print("pos", ap.position, "ap", ap.aperture)
    print("int", m.optics.intensity)
    I0 = m.optics.intensity
    for k in [0, 0.1, -0.1, 0.2, -0.2]:
        m.optics.intensity = I0 + k
        a, px = img(m)
        print("I", I0 + k, px, a.min(), a.max(), cen(a))
    m.optics.intensity = I0
    p = ap.position
    for dx, dy in [(5e-6, 0), (0, 5e-6)]:
        ap.position = Point(p.x + dx, p.y + dy)
        print("moved", dx, dy, sk.metrics(m))
        for k in [0, 0.1]:
            m.optics.intensity = I0 + k
            a, px = img(m)
            print("  I", I0 + k, cen(a))
        m.optics.intensity = I0
    ap.position = p
