import numpy as np
from factory.twin import twin, bench
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
sk = bench()
D = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", 5)
    x0, y0, x1, y1 = params["region_nm"]
    m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2e9, y=(y0 + y1) / 2e9))
    for f in (0.54, 0.6):
        m.optics.intensity = f
        d = np.array(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.5).data, float)
        c = ndi.gaussian_filter(d[256:768, 256:768], 1.5)
        lo, hi = np.percentile(c, [0.5, 99.5])
        print(f, "crop mean", c.mean(), "p0.5", lo, "p99.5", hi, "raw std/mean", d[256:768, 256:768].std() / c.mean())
        plt.imsave(D + "e7_%.2f.png" % f, np.clip((c - lo) / (hi - lo + 1e-9), 0, 1), cmap="gray")
