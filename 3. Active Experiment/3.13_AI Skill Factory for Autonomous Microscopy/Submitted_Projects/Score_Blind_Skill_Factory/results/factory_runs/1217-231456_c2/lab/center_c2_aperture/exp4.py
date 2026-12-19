import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", 7)
    mags = sorted(set(v.nominal for v in m.optics.magnification.available_values))
    print(mags[:12])
    allv = list(m.optics.magnification.available_values)
    seen = set()
    for v in allv:
        if v.nominal > 30000 or v.nominal in seen:
            continue
        seen.add(v.nominal)
        m.optics.magnification.value = v
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.05)
        print(v.nominal, v.label, "px(256)=%.1f nm" % (im.metadata.binary_result.pixel_size.x * 1e9))
