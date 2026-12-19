"""try2 実験1: 開始位置と +2um x/y 探り位置で、各強度の円盤の余裕（縁までの px）を測る。"""
import sys
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point
from factory.twin import twin, bench

sk = bench()


def disc(m, I, size=512):
    m.optics.intensity = float(I)
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, 0.1)
    d = im.data.astype(float)
    px = float(im.metadata.binary_result.pixel_size.x)
    p1, p99 = np.percentile(d, 1), np.percentile(d, 99)
    if p99 - p1 < 0.5 * max(p99, 1e-9):
        return dict(why="uniform", px=px)
    g = ndi.gaussian_filter(d, 1.5)
    mask = g > threshold_otsu(g)
    lab, n = ndi.label(mask)
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    mk = ndi.binary_fill_holes(lab == 1 + int(np.argmax(sizes)))
    ys, xs = np.nonzero(mk)
    H, W = d.shape
    margin = min(xs.min(), W - 1 - xs.max(), ys.min(), H - 1 - ys.max())
    return dict(why="ok", margin=int(margin), area=int(mk.sum()), cx=(xs.mean() - W / 2) * px * 1e6,
                cy=(ys.mean() - H / 2) * px * 1e6, px=px, shape=d.shape, rx=(xs.max() - xs.min()) / 2, ry=(ys.max() - ys.min()) / 2)


seeds = [int(s) for s in sys.argv[1:]] or [497, 31, 92]
with twin(slot=15) as port:
    m = sk.connect(port)
    mags = list(m.optics.magnification.available_values)
    for seed in seeds:
        params, truth = sk.prepare(m, "center_c2_aperture", seed)
        C2 = m.optics.aperture_mechanisms.C2
        p0 = C2.position
        I0 = m.optics.intensity
        mag0 = m.optics.magnification.value
        m.optics.magnification.value = min(mags, key=lambda v: v.nominal)
        print("seed", seed, "metric0=%.4f" % sk.metrics(m)["c2Aperture"], "I0=%.4f" % I0, "p0=(%.2f,%.2f)um" % (p0.x * 1e6, p0.y * 1e6))
        for name, (dx, dy) in (("start", (0, 0)), ("x+2", (2e-6, 0)), ("y+2", (0, 2e-6))):
            C2.position = Point(p0.x + dx, p0.y + dy)
            for dI in (-0.06, -0.05, -0.04, -0.03, 0.04, 0.06, 0.075, 0.09):
                r = disc(m, I0 + dI)
                if r["why"] == "ok":
                    print("  %-5s dI=%+.3f margin=%3d area=%6d rx=%5.1f ry=%5.1f c=(%+7.3f,%+7.3f)um px=%.3gm" % (name, dI, r["margin"], r["area"], r["rx"], r["ry"], r["cx"], r["cy"], r["px"]))
                else:
                    print("  %-5s dI=%+.3f %s" % (name, dI, r["why"]))
        C2.position = p0
        m.optics.magnification.value = mag0
        m.optics.intensity = I0
