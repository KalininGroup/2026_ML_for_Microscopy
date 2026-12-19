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
    o = m.optics
    print("intensity", o.intensity, "spot", o.spot_size_index)
    try:
        print("limits", o.intensity_limits)
    except Exception as e:
        print("nolimits", e)
    for I in [0.457, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8]:
        o.intensity = I
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1)
        d = img.data.astype(float)
        thr = 0.5 * np.percentile(d, 99.5)
        frac = (d > thr).mean()
        print("I", I, "readback", o.intensity, "t", round(time.time() - t0, 2),
              "mean", round(d.mean(), 1), "p50", np.percentile(d, 50), "p99.5", np.percentile(d, 99.5),
              "frac>half", round(frac, 3), "equiv diam px", round(2 * np.sqrt(frac * 256 * 256 / np.pi), 1))
    # save a larger image at the highest intensity
    for I in [0.7]:
        o.intensity = I
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5)
        d = img.data.astype(float)
        np.save(LAB + f"spread_{seed}_{I}.npy", d)
        lo, hi = np.percentile(d, [1, 99])
        plt.figure(figsize=(10, 10)); plt.imshow(d, cmap="gray", vmin=lo, vmax=hi); plt.savefig(LAB + f"spread_{seed}_{I}.png", dpi=80); plt.close()
        print("saved", I, d.mean(), d.std(), lo, hi)
