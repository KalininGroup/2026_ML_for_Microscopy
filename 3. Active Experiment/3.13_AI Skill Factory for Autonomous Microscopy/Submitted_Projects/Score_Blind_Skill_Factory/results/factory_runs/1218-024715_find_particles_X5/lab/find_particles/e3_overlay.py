import json, math, sys, collections
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 157
with twin(slot=21) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params, truth)
    cfg = sk._cfg(m)
    o = m.optics
    o.intensity = 0.62
    f = o.focusing.tem
    f0 = f.defocus
    res = {}
    for dfn in (0, -1500):
        f.defocus = f0 + dfn * 1e-9
        d = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0).data.astype(float)
        np.save(LAB + f"e3_{seed}_{dfn}.npy", d)
    f.defocus = f0
    mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
    print({k: (v if k != "objects" else (type(v).__name__, len(v), str(v)[:300])) for k, v in mt.items()})
    tcx, tcy = truth["centre_nm"][0] + truth["offset_nm"][0], truth["centre_nm"][1] + truth["offset_nm"][1]
    ps = sk._particles("MgO_Au_ZnO_powder", tcx - 1500, tcy - 1500, tcx + 1500, tcy + 1500)
    print("n true in 3um field", len(ps))
    print(ps[0])
    print(collections.Counter((p["material"], p["shape"]) for p in ps))
    ed = np.array([p["equivalent_diameter_nm"] for p in ps])
    print("eqd pct", np.percentile(ed, [0, 10, 25, 50, 75, 90, 100]))
    json.dump({"truth": {k: list(v) for k, v in truth.items()}, "ps": ps}, open(LAB + f"e3_{seed}.json", "w"), default=float)
