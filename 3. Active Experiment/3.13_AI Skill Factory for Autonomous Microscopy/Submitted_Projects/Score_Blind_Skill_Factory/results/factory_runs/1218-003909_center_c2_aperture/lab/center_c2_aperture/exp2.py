import json, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7


def meas(m, size=512, t=0.2):
    d = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, t).data.astype(float)
    hi = np.percentile(d, 99.5)
    bg = np.percentile(d, 2)
    mask = d > bg + 0.5 * (hi - bg)
    n = mask.sum()
    if n < 50:
        return None
    ys, xs = np.nonzero(mask)
    return xs.mean(), ys.mean(), np.sqrt(n / np.pi), d.min(), hi


with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", seed)
    mt = sk.metrics(m)
    print("c2Aperture", mt["c2Aperture"], "beamShift", mt["beamShift"])
    c2 = m.optics.aperture_mechanisms.C2
    p0 = c2.position
    print("p0", p0)
    ints = [0.44, 0.457, 0.48, 0.50, 0.52, 0.54]

    def sweep(tag):
        out = []
        for iv in ints:
            m.optics.intensity = iv
            r = meas(m)
            out.append(r)
            print(tag, iv, None if r is None else "cx=%.2f cy=%.2f r=%.1f min=%.0f hi=%.0f" % r)
        return out

    sweep("base")
    for tag, dx, dy in [("+x3um", 3e-6, 0), ("+y3um", 0, 3e-6), ("+x-6um", -3e-6, 0)]:
        t0 = time.time()
        c2.position = Point(p0.x + dx, p0.y + dy)
        print("move time", time.time() - t0, "pos now", c2.position, "metric", sk.metrics(m)["c2Aperture"])
        sweep(tag)
    c2.position = p0
    print("restored", c2.position, sk.metrics(m)["c2Aperture"])
