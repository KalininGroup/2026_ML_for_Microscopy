import json, numpy as np
from factory.twin import twin, bench
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
D = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", 5)
    print(params, truth)
    print(m.optics.magnification.value, m.specimen.stage.position)
    for sz in (1024, 2048):
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, sz, 0.5)
        d = np.array(img.data, float)
        print(sz, d.shape, img.metadata.binary_result.pixel_size.x, d.mean(), d.std())
        plt.imsave(D + "e1_%d.png" % sz, d, cmap="gray")
        print(json.loads(sk.mlm.metrics(m)) if False else "")
    print(json.loads(sk.cfg(m).get_value("twin.mtruth"))["last"] if hasattr(sk, "cfg") else "")
    print(sk.metrics(m))
