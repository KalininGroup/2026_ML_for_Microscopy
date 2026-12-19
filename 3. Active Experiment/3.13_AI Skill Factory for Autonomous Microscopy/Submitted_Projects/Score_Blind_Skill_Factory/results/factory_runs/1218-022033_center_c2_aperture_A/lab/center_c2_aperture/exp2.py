import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
sk = bench()
Is = [0.40, 0.43, 0.45, 0.46, 0.47, 0.49, 0.52, 0.56]
with twin(slot=11) as port:
    m = sk.connect(port)
    sk.prepare(m, "center_c2_aperture", 7)
    
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for a, I in zip(ax.ravel(), Is):
        m.optics.intensity = I
        i = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.5)
        d = i.data.astype(float)
        a.imshow(d, cmap="gray"); a.set_title(f"{I} max={d.max():.2g}")
    plt.savefig("results/factory_runs/1218-022033_center_c2_aperture_A/lab/center_c2_aperture/sweep.png", dpi=60)
