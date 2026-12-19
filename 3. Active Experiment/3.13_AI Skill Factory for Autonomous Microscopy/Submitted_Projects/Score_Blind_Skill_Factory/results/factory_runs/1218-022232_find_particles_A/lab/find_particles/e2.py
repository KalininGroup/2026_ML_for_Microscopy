import json, numpy as np, sys
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sk = bench()
LAB = "<repo>/results/factory_runs/1218-022232_find_particles_A/lab/find_particles/"
with twin(slot=23) as port:
    m = sk.connect(port)
    seed = 7
    params, truth = sk.prepare(m, "find_particles", seed)
    i0 = m.optics.intensity
    print("i0", i0)
    fig, axs = plt.subplots(2, 4, figsize=(20, 10))
    for ax, f in zip(axs.ravel(), [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3]):
        m.optics.intensity = i0 * f
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 1.0)
        d = np.array(img.data, float)
        c = d[200:312, 200:312].mean(); k = np.mean([d[:60, :60].mean(), d[-60:, -60:].mean(), d[:60, -60:].mean(), d[-60:, :60].mean()])
        print(f, m.optics.intensity, "mean", d.mean(), "centre", c, "corner", k, "std/mean centre", d[200:312, 200:312].std() / c)
        ax.imshow(d, cmap="gray"); ax.set_title(str(f))
    fig.savefig(LAB + "e2.png", dpi=50)
