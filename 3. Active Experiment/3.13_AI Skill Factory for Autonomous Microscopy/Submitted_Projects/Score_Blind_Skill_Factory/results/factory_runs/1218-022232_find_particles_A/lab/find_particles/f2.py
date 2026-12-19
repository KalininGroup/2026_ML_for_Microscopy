import json, math, time, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
D = "results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
with twin(slot=23) as port:
    m = sk.connect(port)
    mags = list(m.optics.magnification.available_values)
    print([v.nominal for v in mags])
    params, truth = sk.prepare(m, "find_particles", 403)
    print(m.optics.magnification.value.nominal, m.optics.intensity)
    for target in (10000, 8000):
        v = min(mags, key=lambda v: abs(math.log(v.nominal / target)))
        m.optics.magnification.value = v
        for n, ex in ((2048, 1.0),):
            t = time.time()
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, ex)
            last = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
            print(v.nominal, n, ex, time.time() - t, img.metadata.binary_result.pixel_size.x * 1e9, last["field_nm"], last["centre_nm"], np.asarray(img.data).std())
            np.save(D + "f2_%d.npy" % v.nominal, np.asarray(img.data, float))
