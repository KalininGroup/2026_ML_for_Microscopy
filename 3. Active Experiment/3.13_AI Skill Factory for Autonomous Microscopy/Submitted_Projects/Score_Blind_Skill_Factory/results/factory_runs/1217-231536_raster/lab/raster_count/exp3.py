import json, math, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from skimage import io as skio
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1217-231536_raster/lab/raster_count/"
sk = bench()
seed = 7
def save(a, name, lo=None, hi=None):
    if lo is None:
        lo, hi = np.percentile(a, [0.5, 99.5])
    skio.imsave(LAB + name, (np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8), check_contrast=False)

with twin(slot=19) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", seed)
    o = m.optics
    cfg = m.service.autoscript.server.configuration
    for inten in (0.457, 0.42, 0.38, 0.34, 0.30):
        o.intensity = inten
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)
        dt = time.time() - t0
        a = img.data.astype(float)
        sm = ndi.gaussian_filter(a, 4)
        thr = 0.5 * np.percentile(sm, 99)
        lit = sm > thr
        # equivalent diameter of lit area in nm (pixel 2.936 nm)
        px = img.metadata.binary_result.pixel_size.x * 1e9
        d_nm = 2 * math.sqrt(lit.sum() / math.pi) * px
        inside = a[ndi.binary_erosion(lit, iterations=40)]
        print("int", inten, "dt %.1f" % dt, "lit frac %.3f" % lit.mean(), "d_nm %.0f" % d_nm,
              "inside mean %.0f std %.0f (rel %.3f)" % (inside.mean() if inside.size else -1, inside.std() if inside.size else -1, inside.std() / inside.mean() if inside.size else -1))
        save(a, f"exp3_int{inten}.png", *np.percentile(inside, [0.5, 99.5]) if inside.size else (None, None))
