import json, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 2
offs = [float(v) for v in sys.argv[2:]] or [0, 1000, -1000, 3000, -3000]
with twin(slot=31) as port:
    m = sk.connect(port)
    cfg = m.service.autoscript.server.configuration
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    I0 = o.intensity
    o.intensity = I0 + 0.10
    f = o.focusing.tem
    d0 = f.defocus
    print("seed", seed, params, "defocus truth", sk.metrics(m)["defocus_nm"], flush=True)
    rec = {}
    for dnm in offs:
        f.defocus = d0 + dnm * 1e-9
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 2.0)
        d = img.data.astype(np.float32)
        mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
        print("dfocus", dnm, "truth defocus", sk.metrics(m)["defocus_nm"], "dt %.1f" % (time.time() - t0), "median", np.median(d), flush=True)
        rec["img_%d" % int(dnm)] = d
        if "mt" not in rec:
            rec["mt"] = json.dumps(mt, default=str)
    f.defocus = d0
    o.intensity = I0
    np.savez_compressed(LAB + "t3d_seed%d.npz" % seed, offs=np.array(offs), **rec)
