import json, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point
from PIL import Image

OUT = "results/factory_runs/1217-231456_c2/lab/center_c2_aperture/"
sk = bench()
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7
MAG = float(sys.argv[2]) if len(sys.argv) > 2 else 8300


def snap(m, size=256, t=0.1):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, t)
    return im.data.astype(float), im.metadata.binary_result.pixel_size.x


def disc(d):
    lo, hi = np.percentile(d, 2), np.percentile(d, 98)
    if hi - lo < 0.3 * max(hi, 1):
        return None
    mask = d > 0.5 * (lo + hi)
    ys, xs = np.nonzero(mask)
    n = d.shape[0]
    border = bool(mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any())
    return xs.mean() - n / 2, ys.mean() - n / 2, mask.mean(), border


with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", SEED)
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: abs(v.nominal - MAG))
    print("mag", m.optics.magnification.value.nominal, "metric", sk.metrics(m)["c2Aperture"])
    tiles = []
    for I in np.arange(0.10, 0.95, 0.05):
        m.optics.intensity = float(I)
        t0 = time.time()
        d, px = snap(m)
        dt = time.time() - t0
        r = disc(d)
        print("I %.2f mean %.0f px %.1fnm dt %.2f" % (I, d.mean(), px * 1e9, dt),
              None if r is None else "c=(%.1f,%.1f) area=%.3f border=%s" % r)
        tiles.append(((d - d.min()) / (np.ptp(d) + 1e-9) * 255).astype(np.uint8))
    rows = [np.hstack(tiles[i:i + 6]) for i in range(0, 12, 6)]
    Image.fromarray(np.vstack(rows)).save(OUT + "e3_scan_seed%d.png" % SEED)
