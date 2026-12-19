import json, numpy as np
from factory.twin import twin, bench
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
D = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", 5)
    i0 = m.optics.intensity
    print("intensity", i0)
    for f in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        try:
            m.optics.intensity = f
        except Exception as e:
            print(f, "err", e); continue
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.3)
        d = np.array(img.data, float)
        lit = (d > 0.5 * d.max()).mean()
        print(f, m.optics.intensity, "lit frac", round(lit, 3), "mean", d.mean(), "std/mean", d.std() / d.mean())
        plt.imsave(D + "e2_%.1f.png" % f, d, cmap="gray")
