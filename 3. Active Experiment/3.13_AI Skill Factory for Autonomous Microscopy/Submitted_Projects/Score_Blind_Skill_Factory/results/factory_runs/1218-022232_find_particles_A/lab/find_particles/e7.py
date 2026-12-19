import numpy as np, json
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
with twin(slot=23) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 7)
    i0 = m.optics.intensity
    mags = sorted(list(m.optics.magnification.available_values), key=lambda v: v.nominal)
    v = [x for x in mags if x.nominal == 8300][0]
    m.optics.magnification.value = v
    m.optics.intensity = i0 * 0.6
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, 2.0)
    d = np.array(img.data, float)
    np.save(LAB + "e7_d.npy", d)
    mt = json.loads(sk._cfg(m).get_value("twin.mtruth"))["last"]
    print(mt, img.metadata.binary_result.pixel_size.x)
    print(truth, d.mean())
    P = sk._particles("MgO_Au_ZnO_powder", mt["centre_nm"][0] - 3600, mt["centre_nm"][1] - 3600, mt["centre_nm"][0] + 3600, mt["centre_nm"][1] + 3600)
    T = np.array([[p["x_nm"], p["y_nm"], p["equivalent_diameter_nm"]] for p in P])
    np.save(LAB + "e7_T.npy", T)
    np.save(LAB + "e7_c.npy", np.array(mt["centre_nm"]))
