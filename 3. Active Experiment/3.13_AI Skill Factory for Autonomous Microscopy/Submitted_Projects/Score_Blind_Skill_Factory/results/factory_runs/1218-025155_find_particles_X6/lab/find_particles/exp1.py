import json, time, math
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from PIL import Image

LAB = "results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/"
sk = bench()


def save(a, name):
    a = a.astype(float)
    lo, hi = np.percentile(a, [0.5, 99.5])
    a = np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1)
    Image.fromarray((a * 255).astype(np.uint8)).save(LAB + name)


with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 7)
    print(params, truth)
    print(sk.metrics(m))
    mags = list(m.optics.magnification.available_values)
    print([v.nominal for v in mags])
    print("cur mag", m.optics.magnification.value)
    for size, t in [(512, 0.2), (1024, 0.5), (2048, 0.5)]:
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, t)
        dt = time.time() - t0
        print(size, t, img.data.shape, img.data.dtype, img.metadata.binary_result.pixel_size.x, dt, img.data.mean(), img.data.std())
        print(json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"].keys() if hasattr(sk, "_cfg") else "")
        save(img.data, "start_%d.png" % size)
    print(json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"])
    print(m.specimen.stage.position)
