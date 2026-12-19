"""try2 実験2: try1 を seed 31, 92, 497 の順に同じツインで走らせ、各枚で円盤が None になった理由を出す。"""
import sys, importlib.util
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from autoscript_tem_microscope_client.enumerations import CameraType
from factory.twin import twin, bench

path = sys.argv[1]
seeds = [int(s) for s in sys.argv[2:]]
spec = importlib.util.spec_from_file_location("sk_under_test", path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()

orig = mod._Ctx.disc
def disc(self, intensity):
    r = orig(self, intensity)
    pos = self.m.optics.aperture_mechanisms.C2.position
    if r is None:
        im = self.m.acquisition.acquire_camera_image(CameraType.BM_CETA, self.size, self.exposure)
        d = im.data.astype(float)
        p1, p99 = np.percentile(d, 1), np.percentile(d, 99)
        g = ndi.gaussian_filter(d, 1.5); mk = g > threshold_otsu(g)
        lab, n = ndi.label(mk); sizes = ndi.sum(mk, lab, range(1, n + 1))
        mk = ndi.binary_fill_holes(lab == 1 + int(np.argmax(sizes)))
        ys, xs = np.nonzero(mk)
        print("   NONE I=%.3f size=%d pos=(%.2f,%.2f) uniform=%s bbox x[%d,%d] y[%d,%d] shape=%s area=%d" % (
            intensity, self.size, pos.x * 1e6, pos.y * 1e6, (p99 - p1 < 0.5 * max(p99, 1e-9)), xs.min(), xs.max(), ys.min(), ys.max(), d.shape, mk.sum()))
    else:
        print("   ok   I=%.3f size=%d pos=(%.2f,%.2f) c=(%.3f,%.3f)um" % (intensity, self.size, pos.x * 1e6, pos.y * 1e6, r[0] * 1e6, r[1] * 1e6))
    return r
mod._Ctx.disc = disc

import time
with twin(slot=15) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "center_c2_aperture", seed)
        before = sk.metrics(m)["c2Aperture"]
        print("seed", seed, "before=%.4f" % before)
        t = time.time()
        res = mod.run(m, **params)
        dt = time.time() - t
        after = sk.metrics(m)["c2Aperture"]
        print("  -> after=%.4f %s %.1fs %s" % (after, "PASS" if after < 0.01 else "FAIL", dt, {k: v for k, v in res.items()}))
