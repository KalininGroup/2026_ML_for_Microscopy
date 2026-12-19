import json, math, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

LAB = "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2
with twin(slot=33) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    cfg = sk._cfg(m)
    mg = m.optics.magnification.value
    print("mag", mg, [a for a in dir(mg) if not a.startswith("_")])
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2)
    md = img.metadata
    print([a for a in dir(md) if not a.startswith("_")])
    for k in dir(md):
        if k.startswith("_"):
            continue
        try:
            v = getattr(md, k)
            if not callable(v):
                print(" md.", k, str(v)[:300])
        except Exception as e:
            pass
    mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
    print({k: (v if k != "objects" else len(v)) for k, v in mt.items()})
    print("intensity", m.optics.intensity)
    # effect of C2 on the image centre
    for iv in (0.457138, 0.607138, 0.657138):
        m.optics.intensity = iv
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2)
        a = img.data.astype(float)
        mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
        print("C2", iv, "centre", mt["centre_nm"], "mean", a.mean(), "min/max", a.min(), a.max(), "t", time.time() - t0)
    m.optics.intensity = 0.657138
    p0 = m.specimen.stage.position
    print("stage0", p0.x * 1e9, p0.y * 1e9)
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0)
    mt0 = json.loads(cfg.get_value("twin.mtruth"))["last"]
    c0 = np.array(mt0["centre_nm"])
    print("centre0", c0, "pix", img.metadata.binary_result.pixel_size.x * 1e9)
    np.save(LAB + "t3e1_ref.npy", img.data)
    for dx, dy in ((1000, 0), (0, 1000), (-1000, 0), (0, -1000), (1500, 1500)):
        m.specimen.stage.absolute_move(StagePosition(x=p0.x + dx * 1e-9, y=p0.y + dy * 1e-9))
        p = m.specimen.stage.position
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0)
        mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
        c = np.array(mt["centre_nm"])
        print("cmd", (dx, dy), "readback", (p.x * 1e9 - p0.x * 1e9, p.y * 1e9 - p0.y * 1e9), "true centre shift", c - c0)
        np.save(LAB + "t3e1_%d_%d.npy" % (dx, dy), img.data)
    print(sk.metrics(m))
