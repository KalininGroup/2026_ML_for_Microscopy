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
    print([(v.nominal, v.calibrated) for v in mags])
    print("cur mag", m.optics.magnification.value.nominal)
    cfg = sk._cfg(m)
    a0 = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)
    p0 = a0.metadata.binary_result.pixel_size.x * 1e9
    print("start pix 1024:", p0)
    for nom in (7000, 10000):
        mg = min(mags, key=lambda v: abs(v.nominal - nom))
        m.optics.magnification.value = mg
        for n, t in ((4096, 1.0), (2048, 1.0)):
            t0 = time.time()
            try:
                img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
            except Exception as ex:
                print("fail", mg.nominal, n, repr(ex)[:200])
                continue
            dt = time.time() - t0
            a = img.data.astype(float)
            pix = img.metadata.binary_result.pixel_size.x * 1e9
            print("mag", mg.nominal, "N", n, "t", t, "time %.1f" % dt, a.shape, "mean %.1f std %.1f" % (a.mean(), a.std()), "pix", pix, "fov um", pix * a.shape[0] / 1e3)
            mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
            print({k: (v if k != "objects" else len(v)) for k, v in mt.items()})
            lo, hi = np.percentile(a, [1, 99])
            b = a[:1024, :1024] if n == 4096 else a[:1024, :1024]
            iio.imwrite(LAB + "e4_s%d_m%d_n%d_crop.png" % (seed, mg.nominal, n), (np.clip((b - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))
            k = n // 1024
            small = a.reshape(1024, k, 1024, k).mean(axis=(1, 3)) if k > 1 else a
            lo, hi = np.percentile(small, [0.5, 99.5])
            iio.imwrite(LAB + "e4_s%d_m%d_n%d_full.png" % (seed, mg.nominal, n), (np.clip((small - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8))
    print(m.specimen.stage.position)
