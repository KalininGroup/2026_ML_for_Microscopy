import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.structures import Point
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()

def imgs(m, I):
    m.optics.intensity = I
    return np.asarray(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1).data, float)

def ests(a):
    lo, hi = np.percentile(a, 2), a.max()
    ys, xs = np.mgrid[:a.shape[0], :a.shape[1]]
    out = []
    for f in (0.3, 0.5, 0.7):
        w = a > lo + f * (hi - lo)
        out.append([xs[w].mean(), ys[w].mean()])
    # edge-based: bounding box centre of 50% mask
    w = a > lo + 0.5 * (hi - lo)
    out.append([(xs[w].min() + xs[w].max()) / 2, (ys[w].min() + ys[w].max()) / 2])
    # circle fit: boundary pixels
    from scipy import ndimage
    b = w & ~ndimage.binary_erosion(w)
    X, Y = xs[b], ys[b]
    A = np.c_[2 * X, 2 * Y, np.ones(X.size)]
    s = np.linalg.lstsq(A, X**2 + Y**2, rcond=None)[0]
    out.append([s[0], s[1]])
    return np.array(out)

with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", 7)
    I0 = m.optics.intensity
    ap = m.optics.aperture_mechanisms.C2
    p0 = ap.position
    J = np.array([[3.76, 0.90], [0.56, -2.30]]) * 1e6
    def d_at(x, I1=I0 - 0.012, I2=I0 + 0.036):
        ap.position = Point(*x)
        r = ests(imgs(m, I2)) - ests(imgs(m, I1))
        m.optics.intensity = I0
        return r
    x = np.array([p0.x, p0.y])
    for it in range(3):
        d = d_at(x)[1]
        x = x - np.linalg.solve(J, d)
    print("metric at conv", sk.metrics(m)["c2Aperture"])
    print("est order: m0.3 m0.5 m0.7 bbox circle")
    for dx in (0, 0.7e-6):
        for dy in (0, -0.3e-6):
            xx = x + np.array([dx, dy])
            for name, pr in (("A", (-0.012, 0.036)), ("B", (-0.03, 0.06))):
                d = d_at(xx, I0 + pr[0], I0 + pr[1])
                print(dx * 1e6, dy * 1e6, name, round(sk.metrics(m)["c2Aperture"], 4), np.round(d, 2).tolist())
