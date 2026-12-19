import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()

def cen(m, I, mode):
    m.optics.intensity = I
    a = np.asarray(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1).data, float)
    lo, hi = np.percentile(a, 2), a.max()
    if mode == 0:
        w = a > lo + 0.5 * (hi - lo)
        ys, xs = np.nonzero(w)
        return np.array([xs.mean(), ys.mean()]), w.mean()
    w = np.clip((a - lo) / (hi - lo) - 0.2, 0, None)
    ys, xs = np.mgrid[:a.shape[0], :a.shape[1]]
    return np.array([(w * xs).sum() / w.sum(), (w * ys).sum() / w.sum()]), (a > lo + .5 * (hi - lo)).mean()

with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", 7)
    I0 = m.optics.intensity
    ap = m.optics.aperture_mechanisms.C2
    p0 = ap.position
    print("start", sk.metrics(m), p0.x, p0.y, I0)
    for k in range(-3, 4):
        ap.position = Point(p0.x + k * 4e-6, p0.y)
        met = sk.metrics(m)["c2Aperture"]
        row = []
        for (a, b) in ((-0.012, 0.036), (-0.03, 0.06), (-0.01, 0.02)):
            for mode in (0, 1):
                c1, f1 = cen(m, I0 + a, mode)
                c2, f2 = cen(m, I0 + b, mode)
                row.append(np.round(c2 - c1, 2).tolist())
        m.optics.intensity = I0
        print(k, round(met, 4), row)
