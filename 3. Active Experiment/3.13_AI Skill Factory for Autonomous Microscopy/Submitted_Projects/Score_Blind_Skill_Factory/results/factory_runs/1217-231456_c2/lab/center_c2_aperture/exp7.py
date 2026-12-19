import sys, time, json
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point

sk = bench()
SEEDS = [int(s) for s in sys.argv[1:]] or [7]
IS = (0.40, 0.45, 0.50, 0.55)


def centre(m, I):
    m.optics.intensity = float(I)
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1)
    d = im.data.astype(float)
    px = im.metadata.binary_result.pixel_size.x
    g = ndi.gaussian_filter(d, 1.5)
    mask = g > threshold_otsu(g)
    lab, n = ndi.label(mask)
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    mk = ndi.binary_fill_holes(lab == 1 + int(np.argmax(sizes)))
    b = bool(mk[0].any() or mk[-1].any() or mk[:, 0].any() or mk[:, -1].any())
    ys, xs = np.nonzero(mk)
    return (xs.mean() - 256) * px * 1e6, (ys.mean() - 256) * px * 1e6, b


def slope(m, tag):
    cs = [centre(m, I) for I in IS]
    c = np.array([[a, b] for a, b, _ in cs])
    flags = [f for _, _, f in cs]
    sl = np.polyfit(IS, c, 1)[0]
    print("%-22s slope=(%.2f,%.2f)um/unit  c(0.45)=(%.2f,%.2f) clipped=%s" % (tag, sl[0], sl[1], c[1, 0], c[1, 1], any(flags)))
    return sl


with twin(slot=15) as port:
    m = sk.connect(port)
    D = m.optics.deflectors
    for SEED in SEEDS:
        params, truth = sk.prepare(m, "center_c2_aperture", SEED)
        mags = list(m.optics.magnification.available_values)
        m.optics.magnification.value = min(mags, key=lambda v: v.nominal)
        C2 = m.optics.aperture_mechanisms.C2
        p = C2.position
        P = [(p.x, p.y)] + [(p.x + dx, p.y + dy) for dx, dy in [(3e-6, 0), (0, 3e-6), (-3e-6, -3e-6)]]
        mets = []
        for q in P:
            C2.position = Point(*q)
            mets.append(sk.metrics(m)["c2Aperture"])
        P = np.array(P) * 1e6
        Am = np.column_stack([np.ones(4), P[:, 0], P[:, 1], (P ** 2).sum(1)])
        co = np.linalg.lstsq(Am, np.array(mets) ** 2, rcond=None)[0]
        a0 = -co[1:3] / (2 * co[3])
        print("=== seed", SEED, "start=(%.1f,%.1f) a0=(%.2f,%.2f)" % (P[0, 0], P[0, 1], a0[0], a0[1]))
        C2.position = Point(a0[0] * 1e-6, a0[1] * 1e-6)
        mt = sk.metrics(m)
        print("metric c2=%.4f gunTilt=%.3f beamShift=%.3f c2Stig=%.3f gunShift=%.3f" % (mt["c2Aperture"], mt["gunTilt"], mt["beamShift"], mt["c2Stig"], mt["gunShift"]))
        print("gun_tilt", D.gun_tilt, "beam_shift", D.beam_shift, "beam_tilt", D.beam_tilt, "gun_shift", D.gun_shift)
        base = slope(m, "at a0")
        for name in ("gun_tilt", "beam_shift"):
            v0 = getattr(D, name)
            mag_ = max(abs(v0.x), abs(v0.y), 1e-6)
            dl = 0.5 * mag_ if mag_ > 1e-6 else 1e-4
            for dx, dy in [(dl, 0), (0, dl)]:
                setattr(D, name, Point(v0.x + dx, v0.y + dy))
                slope(m, "%s +(%.2g,%.2g)" % (name, dx, dy))
            setattr(D, name, v0)
