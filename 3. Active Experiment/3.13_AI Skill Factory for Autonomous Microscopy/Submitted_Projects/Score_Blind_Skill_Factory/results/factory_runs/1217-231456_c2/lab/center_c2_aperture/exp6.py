import sys, time
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from PIL import Image
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

OUT = "results/factory_runs/1217-231456_c2/lab/center_c2_aperture/"
sk = bench()
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7


def meas(m, I):
    m.optics.intensity = float(I)
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1)
    d = im.data.astype(float)
    px = im.metadata.binary_result.pixel_size.x
    p1, p99 = np.percentile(d, 1), np.percentile(d, 99)
    if p99 - p1 < 0.5 * p99:
        return None, d
    g = ndi.gaussian_filter(d, 1.5)
    mask = g > threshold_otsu(g)
    lab, n = ndi.label(mask)
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    mk = ndi.binary_fill_holes(lab == 1 + int(np.argmax(sizes)))
    b = bool(mk[0].any() or mk[-1].any() or mk[:, 0].any() or mk[:, -1].any())
    ys, xs = np.nonzero(mk)
    # second moments -> axes
    cov = np.cov(np.vstack([xs, ys]))
    ev = np.sqrt(np.maximum(np.linalg.eigvalsh(cov), 0)) * 2 * px * 1e6
    return ((xs.mean() - 256) * px * 1e6, (ys.mean() - 256) * px * 1e6, mk.sum() * (px * 1e6) ** 2, b, ev), d


with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", SEED)
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: v.nominal)
    C2 = m.optics.aperture_mechanisms.C2
    p = C2.position
    P = [(p.x, p.y)]
    for dx, dy in [(3e-6, 0), (0, 3e-6), (-3e-6, -3e-6)]:
        P.append((p.x + dx, p.y + dy))
    mets = []
    for q in P:
        C2.position = Point(*q)
        mets.append(sk.metrics(m)["c2Aperture"])
    P = np.array(P) * 1e6
    Amat = np.column_stack([np.ones(4), P[:, 0], P[:, 1], (P ** 2).sum(1)])
    coef = np.linalg.lstsq(Amat, np.array(mets) ** 2, rcond=None)[0]
    k2 = coef[3]
    a0 = -coef[1:3] / (2 * k2)
    print("k=%.4f /um  a0=(%.2f,%.2f) um  start=(%.2f,%.2f)" % (np.sqrt(k2), a0[0], a0[1], P[0, 0], P[0, 1]))
    for lab_, off in [("a0", (0, 0)), ("a0+(4,0)", (4, 0)), ("a0+(0,4)", (0, 4))]:
        q = a0 + np.array(off)
        C2.position = Point(q[0] * 1e-6, q[1] * 1e-6)
        print("== %s metric=%.4f" % (lab_, sk.metrics(m)["c2Aperture"]))
        tiles = []
        for I in np.arange(0.15, 0.80, 0.05):
            r, d = meas(m, I)
            tiles.append(((d - d.min()) / (np.ptp(d) + 1e-9) * 255).astype(np.uint8)[::4, ::4])
            if r is None:
                print("I %.2f None (flat)" % I)
            else:
                print("I %.2f c=(%.2f,%.2f)um area=%.2f border=%s axes=(%.2f,%.2f)" % ((I,) + r[:4] + (r[4][0], r[4][1])))
        Image.fromarray(np.hstack(tiles[:13])).save(OUT + "e6_%s_seed%d.png" % (lab_.replace("(", "").replace(")", "").replace(",", "_").replace("+", "p"), SEED))
