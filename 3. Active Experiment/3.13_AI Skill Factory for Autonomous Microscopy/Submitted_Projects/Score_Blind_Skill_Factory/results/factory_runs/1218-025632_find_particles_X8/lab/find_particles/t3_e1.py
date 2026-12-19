import json, math, sys, time
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "<repo>/results/factory_runs/1218-025632_find_particles_X8/lab/find_particles/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 313

with twin(slot=37) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", seed)
    print(params)
    o = m.optics
    print("mag", o.magnification.value.nominal, "int", o.intensity)
    mech = o.aperture_mechanisms.get_mechanism("Objective")
    print("state", mech.insertion_state, [float(a.diameter) for a in mech.apertures])
    it = float(o.intensity)
    # spread beam until lit
    for k in range(9):
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.1)
        a = img.data.astype(float)
        print("int", round(it, 3), "mean", a.mean(), "px", img.metadata.binary_result.pixel_size.x * 1e9)
        b = a.reshape(8, 64, 8, 64).mean(axis=(1, 3))
        if b.min() > 0.85 * b.max():
            break
        it = min(it + 0.06, 1.0)
        o.intensity = it
    mech.insert()
    fig, ax = plt.subplots(2, 3, figsize=(15, 10))
    aps = sorted(list(mech.apertures), key=lambda s: float(s.diameter))
    for i, ap in enumerate(aps[:3]):
        mech.aperture = ap
        for j, ex in enumerate((0.1, 1.0)):
            img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, ex)
            a = img.data.astype(float)
            c = a[128:384, 128:384]
            print("ap", float(ap.diameter), "ex", ex, "mean %.0f" % a.mean(), "std/mean(center) %.3f" % (c.std() / c.mean()), "min/mean %.3f" % (c.min() / c.mean()))
            ax[j, i].imshow(c, cmap="gray")
            ax[j, i].set_title("ap %s ex %s" % (ap.diameter, ex))
    plt.savefig(LAB + "t3_e1_%d.png" % seed, dpi=70)
    mech.retract()
