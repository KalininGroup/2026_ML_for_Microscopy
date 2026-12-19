import json, math, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
seed = 313

with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    o = m.optics
    cfg = sk._cfg(m)
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    o.intensity = 0.577
    mech.insert()
    aps = sorted(list(mech.apertures), key=lambda s: float(s.diameter))
    mech.aperture = aps[0]
    seq = [0.1, 0.1, 1.0, 0.1, 0.3, 0.1, 3.0, 0.1]
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for i, ex in enumerate(seq):
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, ex)
        dt = time.time() - t0
        a = img.data.astype(float)
        c = a[128:384, 128:384]
        g = c / ndi.gaussian_filter(c, 40) - 1
        mt = json.loads(cfg.get_value("twin.mtruth"))["last"]
        met = sk.metrics(m)
        print(i, "ex", ex, "dt %.1f" % dt, "mean %.0f" % a.mean(), "rms(g) %.4f" % g.std(), "true df %.1f" % met["defocus_nm"],
              "keys", [k for k in mt.keys() if k not in ("objects",)][:14], "drift", met["drift_nm"], "thermal", met["thermal_nm"])
        ax[i // 4, i % 4].imshow(c, cmap="gray")
        ax[i // 4, i % 4].set_title("%d ex %s" % (i, ex))
    plt.savefig(LAB + "t3_e2.png", dpi=60)
    print({k: (v if not isinstance(v, (list, dict)) else str(v)[:100]) for k, v in mt.items() if k != "objects"})
    mech.retract()
