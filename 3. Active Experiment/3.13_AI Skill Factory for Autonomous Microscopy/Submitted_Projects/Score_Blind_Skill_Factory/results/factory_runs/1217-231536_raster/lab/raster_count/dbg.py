import math
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
with twin(slot=19) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "raster_count", 11)
    v = m.optics.magnification.value
    print("value type", type(v), v, getattr(v, "nominal", None))
    for n in (256, 1024):
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, 0.05)
        print(n, im.metadata.binary_result.pixel_size.x * 1e9)
    mags = list(m.optics.magnification.available_values)
    t = min(mags, key=lambda q: abs(math.log(q.nominal / 36700)))
    m.optics.magnification.value = t
    print("set", t.nominal, "now", m.optics.magnification.value)
    for n in (256, 1024):
        im = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, 0.05)
        print(n, im.metadata.binary_result.pixel_size.x * 1e9)
