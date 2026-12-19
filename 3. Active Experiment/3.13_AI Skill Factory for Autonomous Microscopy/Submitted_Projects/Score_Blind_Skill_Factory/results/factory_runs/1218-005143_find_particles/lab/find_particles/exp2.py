import json, time, sys, math
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from skimage import io

LAB = "results/factory_runs/1218-005143_find_particles/lab/find_particles/"
sk = bench()
seed = 7
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    print("intensity", o.intensity, "spot", o.spot_size_index)
    print("beam_shift", o.deflectors.beam_shift, "image_shift", o.deflectors.image_shift)
    for inten in [0.457138, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1, 0.6, 0.8]:
        o.intensity = inten
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.5)
        dt = time.time() - t0
        d = img.data.astype(float)
        mx = np.percentile(d, 99)
        mask = d > 0.5 * mx
        ys, xs = np.nonzero(mask)
        print("I=%.3f time=%.2f p1=%.0f p50=%.0f p99=%.0f frac>half=%.3f cx=%.0f cy=%.0f" % (
            inten, dt, np.percentile(d, 1), np.percentile(d, 50), mx, mask.mean(),
            xs.mean() if len(xs) else -1, ys.mean() if len(ys) else -1))
        lo, hi = np.percentile(d, [0.5, 99.5])
        io.imsave(LAB + "exp2_I%.3f.png" % inten, (np.clip((d - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8), check_contrast=False)
