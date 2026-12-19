import sys, json, base64, zlib, numpy as np
from factory.twin import twin, bench
sk = bench()
D = "results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
s = 403
with twin(slot=23) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", s)
    mags = list(m.optics.magnification.available_values)
    i0 = m.optics.intensity
    m.optics.magnification.value = min(mags, key=lambda v: abs(v.nominal - 8300))
    m.optics.intensity = i0 * 0.6
    from autoscript_tem_microscope_client.enumerations import CameraType
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 2048, 1.0)
    mt = json.loads(sk._cfg(m).get_value("twin.mtruth"))
    print([k for k in mt], {k: v for k, v in mt["last"].items()})
    raw = base64.b64decode(mt["labels"])
    try: raw = zlib.decompress(raw)
    except Exception as e: print("nozlib")
    lab = np.frombuffer(raw, np.uint8)
    print(lab.size, np.unique(lab, return_counts=True))
    n = mt["n"] if "n" in mt else 2048
    lab = lab[: n * n].reshape(n, n)
    np.save(D + "L_%d.npy" % s, lab)
    print("labels n", n)
