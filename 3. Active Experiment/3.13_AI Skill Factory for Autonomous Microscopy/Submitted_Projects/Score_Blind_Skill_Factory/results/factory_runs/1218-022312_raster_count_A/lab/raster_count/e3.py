import numpy as np
from factory.twin import twin, bench
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
D = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", 5)
    for f in (0.36, 0.42, 0.457, 0.5, 0.54):
        m.optics.intensity = f
        d = np.array(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.3).data, float)
        lo, hi = np.percentile(d, [1, 99])
        print(f, "mean", round(d.mean()), "max", round(d.max()), "p1", round(lo), "p99", round(hi), "std/mean", round(d.std() / d.mean(), 3))
        plt.imsave(D + "e3_%.3f.png" % f, np.clip((d - lo) / max(hi - lo, 1e-9), 0, 1), cmap="gray")
