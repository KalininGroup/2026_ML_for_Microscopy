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
    wt = np.clip(a - lo - 0.5*(hi-lo), 0, None)
    return np.array([xs.mean(), ys.mean()]), w.mean(), (xs.mean(), ys.mean())
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", 167)
    ap = m.optics.aperture_mechanisms.C2
    I0 = m.optics.intensity
    p0 = ap.position
    print("start", p0.x, p0.y, I0, sk.metrics(m))
    Is = [I0 - 0.012, I0 + 0.02, I0 + 0.036, I0 + 0.06]
    for dx, dy in [(0, 0), (3e-6, 0), (0, 3e-6), (-3e-6, 0), (0, -3e-6)]:
        ap.position = Point(p0.x + dx, p0.y + dy)
        res = [cen(m, I) for I in Is]
        print(dx, dy, "metric", sk.metrics(m)["c2Aperture"])
        for I, r in zip(Is, res):
            print("   I-I0=%.3f c=%s frac=%.3f" % (I - I0, np.round(r[0], 2), r[1]))
