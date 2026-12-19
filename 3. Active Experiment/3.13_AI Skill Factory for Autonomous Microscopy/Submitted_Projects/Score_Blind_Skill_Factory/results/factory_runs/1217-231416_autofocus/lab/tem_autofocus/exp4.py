"""Robustness of a skill file over many seeds + featureless (hole) fields + extreme starting defocus.
usage: exp4.py <skill.py> <seed list like 1-14> """
import sys, time, importlib.util
import numpy as np
sys.path.insert(0, "<repo>")
from factory.twin import twin, bench
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

path = sys.argv[1]
a, b = sys.argv[2].split("-")
seeds = list(range(int(a), int(b) + 1))
spec = importlib.util.spec_from_file_location("sk_under_test", path)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()


def contrast(m):
    im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1).data.astype(float)
    bp = ndi.gaussian_filter(im, 1.0) - ndi.gaussian_filter(im, 8)
    return bp[32:-32, 32:-32].std() / im.mean()


res = []
with twin(slot=11) as port:
    m = sk.connect(port)
    f = m.optics.focusing.tem
    for seed in seeds:
        sk.prepare(m, "tem_autofocus", seed)
        d0 = sk.metrics(m)["defocus_nm"]
        c = contrast(m)
        t = time.time()
        r = mod.run(m)
        dt = time.time() - t
        d1 = sk.metrics(m)["defocus_nm"]
        res.append(abs(d1))
        print("seed %3d contrast %.4f start %7.0f -> end %7.1f nm  n=%s method=%s  %.2fs" % (seed, c, d0, d1, r.get("n_images"), r.get("method"), dt), flush=True)
    print("max |end| = %.1f nm over %d seeds" % (max(res), len(res)), flush=True)

    # featureless-field hunt: scan stage over a coarse grid, find the lowest-contrast fields
    sk.prepare(m, "tem_autofocus", 3)
    cands = []
    for x in np.linspace(-9e-6, 9e-6, 7):
        for y in np.linspace(-9e-6, 9e-6, 7):
            m.specimen.stage.absolute_move(StagePosition(x=float(x), y=float(y), a=0.0, b=0.0))
            cands.append((contrast(m), x, y))
    cands.sort()
    print("lowest contrasts:", [(round(c, 4), round(x * 1e6, 1), round(y * 1e6, 1)) for c, x, y in cands[:6]], " highest:", round(cands[-1][0], 4), flush=True)
    for c, x, y in cands[:3]:
        for df in (+2.8e-6, -2.8e-6):
            m.specimen.stage.absolute_move(StagePosition(x=float(x), y=float(y), a=0.0, b=0.0))
            f.defocus = 0.0
            d00 = sk.metrics(m)["defocus_nm"]
            f.defocus = float(-d00 * 1e-9 + df)
            d0 = sk.metrics(m)["defocus_nm"]
            t = time.time()
            r = mod.run(m)
            dt = time.time() - t
            d1 = sk.metrics(m)["defocus_nm"]
            print("HOLE-ish (%.1f,%.1f)um contrast %.4f start %7.0f -> end %7.1f nm  n=%s method=%s %.2fs" % (x * 1e6, y * 1e6, c, d0, d1, r.get("n_images"), r.get("method"), dt), flush=True)
