import sys, json, time, importlib.util, numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
from autoscript_tem_microscope_client.enumerations import CameraType
OUT = "results/factory_runs/1217-223050_smoke/lab/tem_autofocus/"
spec = importlib.util.spec_from_file_location("sk_try1", "results/factory_runs/1217-223050_smoke/round1/tem_autofocus/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sk = bench()
TARGET = int(sys.argv[1])

def r1(a):
    hp = (a - ndi.gaussian_filter(a, 10))[16:-16, 16:-16]
    return np.corrcoef(hp[:, :-1].ravel(), hp[:, 1:].ravel())[0, 1], np.corrcoef(hp[:-1].ravel(), hp[1:].ravel())[0, 1]

with twin(slot=11) as port:
    m = sk.connect(port)
    d = m.optics.deflectors
    for seed in range(1, TARGET + 1):
        params, truth = sk.prepare(m, "tem_autofocus", seed)
        if seed < TARGET:
            mod.run(m, **params)
            continue
        info = {"images": 0}
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(16, 4))
        for j, (tx, ty) in enumerate([(0, 0), (-0.01, 0), (0.01, 0), (0, 0)]):
            d.beam_tilt = (tx, ty)
            a, px = mod._snap(m, info)
            print("tilt (%.2f,%.2f): r1 = (%.3f, %.3f)  structured=%s cv=%.4f" % (tx, ty, *r1(a), mod._structured(a), a.std() / a.mean()))
            ax[j].imshow(a, cmap="gray"); ax[j].set_title("tilt %s" % ((tx, ty),))
        fig.savefig(OUT + "exp16_seed%d.png" % TARGET, dpi=50)
        d.beam_tilt = (0, 0)
