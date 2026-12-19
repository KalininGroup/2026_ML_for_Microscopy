import json, time, sys
import numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
sk = bench()
with twin(slot=21) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 157)
    o = m.optics
    print("I", o.intensity, "stage", m.specimen.stage.position.x, m.specimen.stage.position.y)
    d = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 256, 0.1).data.astype(float)
    print("probe at start: centre", d[96:160, 96:160].mean(), "corner", d[:40, :40].mean(), d.mean(), d.max())
    o.intensity = 0.62
    imgs = []
    for dx in (0.0, 800e-9):
        p0 = m.specimen.stage.position
        m.specimen.stage.absolute_move(StagePosition(x=p0.x + dx if dx == 0 else truth["centre_nm"][0] * 1e-9 + dx, y=truth["centre_nm"][1] * 1e-9))
        print("stage after", m.specimen.stage.position.x, m.specimen.stage.position.y)
        img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 1024, 1.0)
        d = img.data.astype(float)
        print("img mean/std/min/max", d.mean(), d.std(), d.min(), d.max(), img.metadata.binary_result.pixel_size.x)
        imgs.append(d)
    for k, d in enumerate(imgs):
        lo, hi = np.percentile(d, [1, 99])
        plt.figure(figsize=(8, 8)); plt.imshow(d, cmap="gray", vmin=lo, vmax=hi); plt.savefig(LAB + f"dbg_{k}.png", dpi=70); plt.close()
    np.save(LAB + "dbg0.npy", imgs[0]); np.save(LAB + "dbg1.npy", imgs[1])
