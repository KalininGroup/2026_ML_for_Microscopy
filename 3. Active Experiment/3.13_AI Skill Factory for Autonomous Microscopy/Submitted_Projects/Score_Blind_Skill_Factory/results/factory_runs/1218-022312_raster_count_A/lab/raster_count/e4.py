import json, numpy as np
from factory.twin import twin, bench
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
D = "<repo>/results/factory_runs/1218-022312_raster_count_A/lab/raster_count/"
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", 5)
    for exp in (0.3, 1.0):
        d = np.array(m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, exp).data, float)
        print("exp", exp, d.mean(), d.std())
    t = json.loads(sk.mlm.cfg(m).get_value("twin.mtruth")) if hasattr(sk, "mlm") else None
    import mlm3.skills as S
    t = json.loads(S._cfg(m).get_value("twin.mtruth"))["last"]
    print({k: (v if not isinstance(v, (list, dict)) or len(str(v)) < 300 else str(v)[:300]) for k, v in t.items()})
    from scipy.ndimage import gaussian_filter
    g = gaussian_filter(d, 3)
    lo, hi = np.percentile(g, [1, 99]); print("smoothed", lo, hi)
    plt.imsave(D + "e4.png", np.clip((g - lo) / (hi - lo + 1e-9), 0, 1), cmap="gray")
