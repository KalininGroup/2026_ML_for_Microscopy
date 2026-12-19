import json, math, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from skimage import io as skio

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
    i0 = o.intensity
    print("intensity", i0)
    for f in (0.0, 0.25, 0.5, 0.75, 1.0):
        o.intensity = i0 * 0 + f if i0 <= 1.5 else i0 * (0.5 + f)
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2)
        a = img.data.astype(float)
        bright = a > 0.5 * np.percentile(a, 99)
        print("f", f, "int", o.intensity, "frac lit", round(bright.mean(), 3), "mean", a.mean(), "p1 p50 p99", np.percentile(a, [1, 50, 99]))
        save(a, f"exp2_int{f}.png")
