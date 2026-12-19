import importlib.util, time
import numpy as np
from factory.twin import twin, bench
sk = bench()
spec = importlib.util.spec_from_file_location("s", "results/factory_runs/1218-022112_eucentric_height_A/loop1/eucentric_height/try2/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
with twin(slot=15) as port:
    m = sk.connect(port)
    sk.prepare(m, "eucentric_height", 86)
    from autoscript_tem_microscope_client.enumerations import CameraType
    for k in range(12):
        a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 128, 0.1).data.astype(float)
        from scipy.ndimage import gaussian_filter
        g = gaussian_filter(a, 3); med = np.median(g)
        print(k, m.optics.intensity, np.percentile(g, 2) / med, np.percentile(g, 98) / med)
        if np.percentile(g, 2) > 0.8 * med and np.percentile(g, 98) < 1.25 * med:
            break
        m.optics.intensity = max(0.0, m.optics.intensity - 0.04)
    f = m.optics.focusing.tem
    ds = list(np.arange(-18.0, 18.1, 3.0))
    for t in (0.1, 0.3):
        cs = mod._scan(m, f, ds, 256, t)
        print(t, " ".join("%.0f:%.4f" % (d, c) for d, c in zip(ds, cs)), mod._vertex(ds, cs, 2))
