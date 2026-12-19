import math, time, sys, importlib.util
import numpy as np
sys.path.insert(0, "results/factory_runs/1217-231436_eucentric/lab/eucentric_height")
from factory.twin import twin, bench
from helpers import grab, set_mag
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SK = "results/factory_runs/1217-231436_eucentric/round1/eucentric_height/try2/skill.py"
spec = importlib.util.spec_from_file_location("skill_try", SK)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
sk = bench()
OUT = "results/factory_runs/1217-231436_eucentric/lab/eucentric_height/"


def stats(m, tag, vals=(0.25, 0.1, 0.5, 0.75, 0.9)):
    set_mag(m, 28500)
    fig, ax = plt.subplots(1, len(vals), figsize=(3 * len(vals), 3))
    for a, v in zip(ax, vals):
        m.optics.intensity = v
        im, px = grab(m)
        print("%s int=%.2f mean=%.1f std=%.2f min=%.0f max=%.0f med=%.0f  px=%.2f nm  stage x,y=%s" % (
            tag, v, im.mean(), im.std(), im.min(), im.max(), np.median(im), px * 1e9,
            (round(m.specimen.stage.position.x * 1e6, 3), round(m.specimen.stage.position.y * 1e6, 3))), flush=True)
        a.imshow(im, cmap="gray"); a.set_title("%s %.2f" % (tag, v), fontsize=8)
    fig.savefig(OUT + "e7_%s.png" % tag, dpi=55)
    plt.close(fig)


with twin(slot=13) as port:
    m = sk.connect(port)
    sk.prepare(m, "eucentric_height", 121)
    print("fresh 121: metrics", {k: sk.metrics(m)[k] for k in ("c2Aperture", "beamShift", "gunTilt", "intensityWalk_nm", "defocus_nm")}, flush=True)
    stats(m, "fresh121")
    p, t = sk.prepare(m, "eucentric_height", 228)
    S.run(m, **p)
    p, t = sk.prepare(m, "eucentric_height", 121)
    print("after-228 121: metrics", {k: sk.metrics(m)[k] for k in ("c2Aperture", "beamShift", "gunTilt", "intensityWalk_nm", "defocus_nm")}, flush=True)
    print("mag", m.optics.magnification.value.nominal, "intensity", m.optics.intensity, "df", m.optics.focusing.tem.defocus)
    stats(m, "after121")
    p, t = sk.prepare(m, "eucentric_height", 301)
    stats(m, "s301")
