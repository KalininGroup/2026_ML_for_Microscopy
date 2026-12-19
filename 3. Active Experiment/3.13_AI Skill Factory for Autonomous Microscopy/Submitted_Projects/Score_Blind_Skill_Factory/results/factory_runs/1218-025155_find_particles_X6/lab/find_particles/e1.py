import json, sys, time, math
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "results/factory_runs/1218-025155_find_particles_X6/lab/find_particles/"
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [354]
with twin(slot=15) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        print("seed", seed, params, truth)
        o = m.optics
        cfg = sk._cfg(m)
        imgs = {}
        for iv in [0.457138, 0.557, 0.607, 0.657, 0.757, 0.957, 0.357, 0.257, 0.457138]:
            o.intensity = iv
            t0 = time.time()
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 0.1)
            dt = time.time() - t0
            last = json.loads(cfg.get_value("twin.mtruth"))["last"]
            a = img.data.astype(float)
            print("I=%.3f dt=%.1f centre_nm=%s px=%s field=%s lod=%s med=%.0f" % (
                iv, dt, last.get("centre_nm"), last.get("pixel_nm"), last.get("field_nm"), last.get("lod"), np.median(a)))
            imgs[iv] = a
        np.savez_compressed(LAB + "e1_seed%d.npz" % seed, **{"i%.3f" % k: v.astype(np.float32) for k, v in imgs.items()})
        print(sorted(last.keys()))
