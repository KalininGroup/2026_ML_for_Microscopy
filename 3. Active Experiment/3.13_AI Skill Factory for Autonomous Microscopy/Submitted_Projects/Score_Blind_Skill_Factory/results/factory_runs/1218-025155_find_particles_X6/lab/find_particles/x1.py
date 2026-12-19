import json, time, math, pickle
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/"
sk = bench()
with twin(slot=15) as port:
    m = sk.connect(port)
    cfg = sk._cfg(m)
    params, truth = sk.prepare(m, "find_particles", 354)
    print(params, truth)
    mags = list(m.optics.magnification.available_values)
    print([round(v.nominal) for v in mags], "current", m.optics.magnification.value)
    o = m.optics
    o.intensity = 0.557138
    t0 = time.time()
    a1 = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0)
    print("20kx 1024 1s", time.time() - t0, a1.metadata.binary_result.pixel_size.x * 1e9)
    last20 = json.loads(cfg.get_value("twin.mtruth"))["last"]
    print("last20 centre", last20["centre_nm"], [k for k in last20.keys()])
    A = np.asarray(a1.data, dtype=float)
    # lower magnification
    target = 10000
    v = min(mags, key=lambda v: abs(math.log(v.nominal / target)))
    print("chosen", v.nominal)
    m.optics.magnification.value = v
    res = {}
    for inten in (0.557138, 0.657138, 0.757138, 0.857138):
        o.intensity = inten
        b = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.05)
        d = np.asarray(b.data, dtype=float)
        print("10kx intensity", inten, "median", np.median(d), "min/med", d.min() / max(np.median(d), 1), "px", b.metadata.binary_result.pixel_size.x * 1e9)
    for n, t in ((2048, 1.0), (4096, 1.0), (4096, 3.0)):
        t0 = time.time()
        try:
            b = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
        except Exception as ex:
            print("fail", n, t, repr(ex)[:200])
            continue
        dt = time.time() - t0
        d = np.asarray(b.data, dtype=float)
        last = json.loads(cfg.get_value("twin.mtruth"))["last"]
        print("10kx", n, t, "dt %.1f" % dt, "px", b.metadata.binary_result.pixel_size.x * 1e9, "median", np.median(d), "centre", last["centre_nm"], d.shape)
        res[(n, t)] = d.astype(np.float32)
        if n == 4096 and t == 3.0:
            pl = [dict(x=p["x_nm"], y=p["y_nm"], deq=float(p["equivalent_diameter_nm"]), shape=p["shape"], asp=float(sk._aspect(p))) for p in last["objects"]["particles"]]
            pickle.dump(dict(last=last["centre_nm"], parts=pl, truth=truth, last20=last20["centre_nm"]), open(LAB + "x1_info.pkl", "wb"))
    np.savez_compressed(LAB + "x1_tiles.npz", A=A.astype(np.float32), **{"b%d_%g" % k: v for k, v in res.items()})
    print("stage", m.specimen.stage.position)
