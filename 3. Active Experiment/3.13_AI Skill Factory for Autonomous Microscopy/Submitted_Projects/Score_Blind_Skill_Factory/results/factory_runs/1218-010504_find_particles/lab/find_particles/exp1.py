import json, math, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from PIL import Image
LAB = "results/factory_runs/1218-010504_find_particles/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print("params", params, "truth", truth)
    print("metrics defocus", sk.metrics(m)["defocus_nm"], "eucZ", sk.metrics(m)["eucentricZ_um"])
    mags = [(v.nominal, v.displayed if hasattr(v, 'displayed') else None) for v in m.optics.magnification.available_values]
    print("mags", mags)
    print("cur mag", m.optics.magnification.value)
    for size, t in ((512, 0.1), (1024, 0.2)):
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, t)
        dt = time.time() - t0
        d = img.data.astype(float)
        print(size, t, "time", round(dt, 2), "shape", d.shape, "mean", d.mean(), "std", d.std(), "px", img.metadata.binary_result.pixel_size.x)
        lo, hi = np.percentile(d, [1, 99])
        Image.fromarray((np.clip((d - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)).save(LAB + "s%d_%d.png" % (seed, size))
    print("mtruth", json.dumps(json.loads(sk._cfg(m).get_value("twin.mtruth")))[:1500])
