import time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
seed = 209
dzs = [0.0, -3000.0, 3000.0, -8000.0, 8000.0]
with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    f = o.focusing.tem
    d0 = f.defocus
    o.magnification.value = next(v for v in o.magnification.available_values if v.nominal == 8300)
    o.intensity = 0.697
    a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1).data.astype(float)
    lev = float(np.median(a))
    ex = float(np.clip(40000.0 / (lev / 0.1 / 16.0), 0.1, 9.5))
    print("aperture-out level (512, 0.1 s)", lev, "exposure for 2048:", ex, flush=True)
    frames = []
    for dz in dzs:
        t0 = time.time()
        f.defocus = d0 + dz * 1e-9
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, ex)
        frames.append(img.data.astype(np.float32))
        print("dz", dz, "readback", f.defocus, "mean %.0f" % frames[-1].mean(), "dt %.1f" % (time.time() - t0), flush=True)
    f.defocus = d0
    np.save(LAB + "u6_frames_%d.npy" % seed, np.array(frames))
    print("true defocus now", sk.metrics(m)["defocus_nm"])
