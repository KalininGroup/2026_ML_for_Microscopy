import numpy as np, sys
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
seed = int(sys.argv[1])
pairs = [(-0.012, 0.06), (0.036, 0.06), (-0.012, 0.036), (-0.03, 0.0)]
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", seed)
    ap = m.optics.aperture_mechanisms.C2
    I0 = m.optics.intensity
    p0 = ap.position
    st = 3e-6
    for a_, b_ in pairs:
        Ia, Ib = I0 + a_, I0 + b_
        def d(p):
            ap.position = Point(float(p[0]), float(p[1]))
            return cen(m, Ib) - cen(m, Ia)
        p = np.array([p0.x, p0.y]); d0 = d(p)
        cols = []
        for k in range(2):
            q = p.copy(); q[k] += st
            cols.append((d(q) - d0) / st)
        J = np.array(cols).T
        for it in range(3):
            p = p - np.linalg.solve(J, d(p))
        dd = d(p)
        print("pair", a_, b_, "resid", np.round(dd, 2), "truth", sk.metrics(m)["c2Aperture"], "pos_um", np.round(p * 1e6, 2))
