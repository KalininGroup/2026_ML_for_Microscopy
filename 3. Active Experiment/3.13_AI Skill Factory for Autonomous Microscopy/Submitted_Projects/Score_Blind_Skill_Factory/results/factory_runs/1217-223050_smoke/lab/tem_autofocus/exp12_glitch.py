import sys, time, importlib.util, numpy as np
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
OUT = "results/factory_runs/1217-223050_smoke/lab/tem_autofocus/"
spec = importlib.util.spec_from_file_location("sk_try1", "results/factory_runs/1217-223050_smoke/round1/tem_autofocus/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
with twin(slot=11) as port:
    m = sk.connect(port)
    for seed in range(1, 13):
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        if seed < 12:
            mod.run(m, **params)
            continue
        p = m.specimen.stage.position
        print("seed 12 stage pos (um): %.3f %.3f  expected %.3f %.3f" % (p.x * 1e6, p.y * 1e6, *[v for v in np.random.default_rng(12).uniform(-2, 2, 2)]))
        ims = []
        for k in range(4):
            a = m.acquisition.acquire_camera_image(CameraType.BM_CETA, 512, 0.2).data.astype(float)
            ims.append(a)
            print("  img %d: mean %.1f std/mean %.4f" % (k, a.mean(), a.std() / a.mean()))
            time.sleep(1.0)
        fig, ax = plt.subplots(1, 4, figsize=(16, 4))
        for a_, im in zip(ax, ims):
            a_.imshow(im, cmap="gray")
        fig.savefig(OUT + "exp12_seed12.png", dpi=50)
        print("mtruth:", sk._cfg(m).get_value("twin.mtruth")[:600])
