import json, numpy as np
from factory.twin import twin, bench
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
sk = bench()
D = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", 5)
    x0, y0, x1, y1 = params["region_nm"]
    m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2e9, y=(y0 + y1) / 2e9))
    for f, exp in ((0.457, 0.02), (0.54, 0.05), (0.54, 0.5), (0.3, 0.5), (0.7, 0.5)):
        m.optics.intensity = f
        d = np.array(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, exp).data, float)
        lo, hi = np.percentile(d, [1, 99])
        print(f, exp, "mean", round(d.mean()), "max", round(d.max()), "p1", round(lo), "p50", round(np.median(d)), "p99", round(hi))
        plt.imsave(D + "e6_%.3f_%.2f.png" % (f, exp), np.clip((d - lo) / (hi - lo + 1e-9), 0, 1), cmap="gray")
