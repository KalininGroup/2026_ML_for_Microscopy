import json, math, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import imageio.v3 as iio

LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2


def save(a, name, mask=None):
    b = a if mask is None else a[mask]
    lo, hi = np.percentile(b, [0.5, 99.5])
    iio.imwrite(LAB + name, (np.clip((a - lo) / (hi - lo + 1e-9), 0, 1) * 255).astype(np.uint8))


with twin(slot=33) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    cfg = sk._cfg(m)
    o = m.optics
    print("intensity", o.intensity, "spot", o.spot_size_index)
    for inten in (None, 0.3, 0.6, 0.8):
        if inten is not None:
            o.intensity = inten
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.5)
        a = img.data.astype(float)
        print("int", o.intensity, "dtype", img.data.dtype, "time %.1f" % (time.time() - t0), "min/med/max", a.min(), np.median(a), a.max(),
              "pix", img.metadata.binary_result.pixel_size.x)
        bright = a > 0.5 * a.max()
        print("  bright frac", bright.mean(), "std in bright", a[bright].std() / a[bright].mean() if bright.any() else None)
        save(a, "e2_s%d_int%.2f.png" % (seed, o.intensity), bright if bright.any() else None)
    print(m.specimen.stage.position)
