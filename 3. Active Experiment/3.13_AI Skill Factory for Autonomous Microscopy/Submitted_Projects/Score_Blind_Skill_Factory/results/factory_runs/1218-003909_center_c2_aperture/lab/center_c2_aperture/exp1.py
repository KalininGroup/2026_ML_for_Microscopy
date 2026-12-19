import json, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import Point
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-003909_center_c2_aperture/lab/center_c2_aperture/"
sk = bench()
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
with twin(slot=11) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "center_c2_aperture", seed)
    print("metrics c2Aperture", sk.metrics(m)["c2Aperture"], "c2LensOffAxis", sk.metrics(m)["c2LensOffAxis_um"])
    am = m.optics.aperture_mechanisms
    print("avail", am.get_available())
    c2 = am.C2
    print("C2 state", c2.insertion_state, "pos", c2.position, "is_enabled", c2.is_enabled, "retractable", c2.is_retractable)
    print("apertures", c2.apertures, "sel", c2.aperture)
    print("mag", m.optics.magnification.value, "intensity", m.optics.intensity)
    t0 = time.time()
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2)
    print("t acquire", time.time() - t0, img.data.shape, img.metadata.binary_result.pixel_size.x)
    ints = [0.30, 0.38, 0.457, 0.52, 0.58, 0.65]
    fig, ax = plt.subplots(2, 3, figsize=(12, 8))
    for a, iv in zip(ax.ravel(), ints):
        m.optics.intensity = iv
        t0 = time.time()
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2)
        d = img.data.astype(float)
        a.imshow(d, cmap="gray"); a.set_title(f"I={iv} mean={d.mean():.1f} max={d.max():.1f}")
        print("I", iv, "mean", d.mean(), "min", d.min(), "max", d.max(), "t", time.time() - t0)
    fig.savefig(LAB + "exp1_%d.png" % seed, dpi=70)
