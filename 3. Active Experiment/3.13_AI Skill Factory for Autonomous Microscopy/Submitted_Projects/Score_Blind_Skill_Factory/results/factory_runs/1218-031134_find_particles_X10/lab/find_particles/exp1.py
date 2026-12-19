import json, math, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import imageio.v3 as iio

LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2
with twin(slot=33) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    mags = list(m.optics.magnification.available_values)
    print([v.nominal for v in mags])
    print("cur mag", m.optics.magnification.value)
    cfg = sk._cfg(m)
    for size, t in ((1024, 0.5), (2048, 0.5)):
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, t)
        dt = time.time() - t0
        a = img.data.astype(float)
        print(size, t, "time", dt, a.shape, a.mean(), a.std(), "pix", img.metadata.binary_result.pixel_size.x)
        mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
        print({k: (v if k != "objects" else len(v)) for k, v in mt.items()})
        lo, hi = np.percentile(a, [1, 99])
        iio.imwrite(LAB + "s%d_%d.png" % (seed, size), (np.clip((a - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))
    print(m.specimen.stage.position)
