import json, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
sk = bench()
seeds = [int(s) for s in sys.argv[1:]] or [157, 89]
CONF = [("a", 0, 4.0, 1024), ("b", -1500, 1.0, 1024), ("b2", -1500, 1.0, 1024), ("c", -1500, 4.0, 1024),
        ("d", -1500, 0.25, 1024), ("e", -4000, 4.0, 1024), ("f", -8000, 4.0, 1024), ("g", -1500, 1.0, 512)]
with twin(slot=21) as port:
    m = sk.connect(port)
    for seed in seeds:
        params, truth = sk.prepare(m, "find_particles", seed)
        cfg = sk._cfg(m)
        o = m.optics
        o.intensity = 0.62
        f = o.focusing.tem
        f0 = f.defocus
        info = {"params": params, "truth": {k: list(v) for k, v in truth.items()}}
        tcx, tcy = truth["centre_nm"][0] + truth["offset_nm"][0], truth["centre_nm"][1] + truth["offset_nm"][1]
        for name, dfn, t, n in CONF:
            f.defocus = f0 + dfn * 1e-9
            t0 = time.time()
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
            wall = time.time() - t0
            d = img.data.astype(float)
            np.save(LAB + f"e4_{seed}_{name}.npy", d)
            print(seed, name, dfn, t, n, "wall", round(wall, 2), "mean", round(d.mean(), 1), "px", img.metadata.binary_result.pixel_size.x)
        f.defocus = f0
        ps = sk._particles("MgO_Au_ZnO_powder", tcx - 1500, tcy - 1500, tcx + 1500, tcy + 1500)
        info["ps"] = ps
        json.dump(info, open(LAB + f"e4_{seed}.json", "w"), default=float)
        print(seed, "params", params, "n true in view", len(ps))
