import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()

def cen(m, I):
    m.optics.intensity = I
    a = np.asarray(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1).data, float)
    lo, hi = np.percentile(a, 2), a.max()
    w = a > lo + 0.5 * (hi - lo)
    ys, xs = np.nonzero(w)
    return np.array([xs.mean(), ys.mean()])

with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", 7)
    I0 = m.optics.intensity
    ap = m.optics.aperture_mechanisms.C2
    p0 = ap.position
    x0, y0 = p0.x, p0.y
    def d_at(x, y):
        ap.position = Point(x, y)
        d = cen(m, I0 + 0.036) - cen(m, I0 - 0.012)
        m.optics.intensity = I0
        return d
    J = np.array([[3.76, 0.90], [0.56, -2.30]]) * 1e6
    x = np.array([x0, y0])
    for it in range(4):
        d = d_at(*x)
        print(it, d, sk.metrics(m)["c2Aperture"])
        x = x - np.linalg.solve(J, d)
    # grid scan
    for dx in (-1.5e-6, -0.5e-6, 0, 0.5e-6, 1.5e-6):
        for dy in (-1.5e-6, 0, 1.5e-6):
            d = d_at(x[0] + dx, x[1] + dy)
            print(round(dx * 1e6, 1), round(dy * 1e6, 1), np.round(d, 2), round(sk.metrics(m)["c2Aperture"], 4))
