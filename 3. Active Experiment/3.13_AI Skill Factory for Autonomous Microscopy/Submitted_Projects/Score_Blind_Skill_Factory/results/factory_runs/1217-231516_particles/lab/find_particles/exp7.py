"""C2 強度で、正解の像中心（mtruth）が動くか。"""
import json
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

sk = bench()
with twin(slot=17) as port:
    m = sk.connect(port)
    cfg = sk._cfg(m)
    params, truth = sk.prepare(m, "find_particles", 7)
    mags = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(mags, key=lambda v: v.nominal)
    p = m.specimen.stage.position
    print("reading", p.x * 1e9, p.y * 1e9, "i0", m.optics.intensity)
    for I in [0.457, 0.235, 0.15, 0.3, 0.4, 0.6, 0.8, 0.235, 0.457]:
        m.optics.intensity = I
        d = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 64, 0.05).data
        L = json.loads(cfg.get_value("twin.mtruth"))["last"]
        C = L["centre_nm"]
        print("I=%.3f centre (%.1f, %.1f)  centre-reading (%.1f, %.1f)  mean %.4g field %.0f" % (
            I, C[0], C[1], C[0] - p.x * 1e9, C[1] - p.y * 1e9, d.mean(), L["field_nm"]), flush=True)
