import json, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 89
with twin(slot=21) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    mags = list(m.optics.magnification.available_values)
    print("mag now", m.optics.magnification.value, [v.nominal for v in mags][:40])
    cfg = sk._cfg(m)
    for size, t in [(1024, 0.5), (2048, 0.5)]:
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, t)
        print(size, t, "time", time.time() - t0, img.data.shape, img.data.dtype, img.metadata.binary_result.pixel_size.x)
        d = img.data.astype(float)
        print(" mean/std", d.mean(), d.std())
        print(json.loads(cfg.get_value("twin.mtruth"))["last"].keys())
        mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
        print({k: (v if k != "objects" else len(v)) for k, v in mt.items()})
        np.save(LAB + f"img_{seed}_{size}.npy", d)
        plt.figure(figsize=(10, 10)); plt.imshow(d, cmap="gray"); plt.savefig(LAB + f"img_{seed}_{size}.png", dpi=80); plt.close()
    print(sk.metrics(m)["defocus_nm"])
