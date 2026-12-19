import json, numpy as np
from factory.twin import twin, bench
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
sk = bench()
import mlm3.skills as S
D = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", 5)
    x0, y0, x1, y1 = params["region_nm"]
    m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2e9, y=(y0 + y1) / 2e9))
    print("stage", m.specimen.stage.position)
    for n, exp in ((1024, 0.5), (2048, 0.5)):
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exp)
        d = np.array(img.data, float)
        t = json.loads(S._cfg(m).get_value("twin.mtruth"))["last"]
        print(n, d.mean(), d.std(), t["centre_nm"], t["lod"], len(t["objects"]["particles"]), "px", img.metadata.binary_result.pixel_size.x)
        lo, hi = np.percentile(d, [1, 99])
        plt.imsave(D + "e5_%d.png" % n, np.clip((d - lo) / (hi - lo + 1e-9), 0, 1), cmap="gray")
    print("true count", len(S._particles("Au_on_holey_carbon", x0 + truth["offset_nm"][0], y0 + truth["offset_nm"][1], x1 + truth["offset_nm"][0], y1 + truth["offset_nm"][1])))
