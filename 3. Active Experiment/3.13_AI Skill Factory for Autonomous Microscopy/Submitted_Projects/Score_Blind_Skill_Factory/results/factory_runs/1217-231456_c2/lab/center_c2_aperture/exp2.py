import json, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point
from PIL import Image

OUT = "results/factory_runs/1217-231456_c2/lab/center_c2_aperture/"
sk = bench()


def snap(m, size=256, t=0.1):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, t)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x


def disc(d):
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    if hi - lo < 0.2 * max(hi, 1):
        return None
    mask = d > 0.5 * (lo + hi)
    ys, xs = np.nonzero(mask)
    n = d.shape[0]
    border = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    return xs.mean() - n / 2, ys.mean() - n / 2, mask.mean(), border


with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", 7)
    print("mags", [v.nominal for v in m.optics.magnification.available_values][:40])
    print("I0", m.optics.intensity)
    print("--- intensity scan @20kx (cx,cy px of 256, area frac, border)")
    for I in np.arange(0.30, 0.66, 0.025):
        m.optics.intensity = float(I)
        d, px = snap(m)
        r = disc(d)
        print("I %.3f mean %.0f" % (I, d.mean()), None if r is None else "c=(%.1f,%.1f) area=%.3f border=%s" % r)
    C2 = m.optics.aperture_mechanisms.C2
    p0 = C2.position
    print("--- aperture moves (metric is ground truth)")
    m.optics.intensity = 0.4
    for dx, dy in [(0, 0), (3e-6, 0), (-3e-6, 0), (0, 3e-6), (0, -3e-6), (6e-6, 0)]:
        C2.position = Point(p0.x + dx, p0.y + dy)
        mt = sk.metrics(m)["c2Aperture"]
        row = []
        for I in (0.35, 0.40, 0.5, 0.55):
            m.optics.intensity = I
            d, px = snap(m)
            r = disc(d)
            row.append(None if r is None else "(%.1f,%.1f,a%.2f)" % r[:3])
        print("d=(%.1f,%.1f)um metric=%.4f" % (dx * 1e6, dy * 1e6, mt), row)
