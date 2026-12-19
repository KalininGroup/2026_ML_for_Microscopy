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
    return np.array([xs.mean(), ys.mean()]), w.mean()

with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", 7)
    I0 = m.optics.intensity
    ap = m.optics.aperture_mechanisms.C2
    p0 = ap.position
    J = np.array([[3.76, 0.90], [0.56, -2.30]]) * 1e6
    x = np.array([p0.x, p0.y])
    for it in range(3):
        ap.position = Point(*x)
        d = cen(m, I0 + 0.036)[0] - cen(m, I0 - 0.012)[0]
        x = x - np.linalg.solve(J, d)
    offs = (-0.05, -0.03, -0.012, 0.0, 0.012, 0.036, 0.06, 0.09)
    for dx, dy in ((0, 0), (0.7e-6, -0.3e-6), (1.2e-6, -0.6e-6)):
        ap.position = Point(x[0] + dx, x[1] + dy)
        print("pos", dx * 1e6, dy * 1e6, "metric", round(sk.metrics(m)["c2Aperture"], 4))
        for o in offs:
            c, f = cen(m, I0 + o)
            print("  dI", o, np.round(c, 2).tolist(), round(f, 3))
        m.optics.intensity = I0
