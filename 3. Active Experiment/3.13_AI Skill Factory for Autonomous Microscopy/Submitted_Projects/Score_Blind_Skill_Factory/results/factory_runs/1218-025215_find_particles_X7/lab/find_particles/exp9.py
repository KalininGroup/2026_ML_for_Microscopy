import sys, importlib.util, json, time
import numpy as np
from scipy import ndimage as ndi
from factory.twin import twin, bench
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try2/skill.py"
spec = importlib.util.spec_from_file_location("sk_try2", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
sk = bench()
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
with twin(slot=27) as port:
    m = sk.connect(port)
    params, truth = sk.prepare(m, "find_particles", 390)
    o = m.optics
    i0 = float(o.intensity)
    mags = list(o.magnification.available_values)
    o.magnification.value = min(mags, key=lambda v: abs(v.nominal - 11000))
    i1, lit, cnt = mod._spread_beam(m, i0)
    for t in (0.5, 2.0, 5.0, 9.0):
        t0 = time.time()
        img, px = mod._acq(m, 1024, t)
        c = ndi.gaussian_filter(mod._flat(img), 1.5)
        mad = 1.4826 * np.median(np.abs(c - np.median(c)))
        print("t", t, "mean", round(img.mean()), "mean/t", round(img.mean() / t), "max", round(img.max()), "min", round(img.min()),
              "frac at max", float((img == img.max()).mean()), "noise(sig1.5)", round(float(mad), 5), "wall", round(time.time() - t0, 1))
        np.save(LAB + "exp9_t%s.npy" % str(t), img.astype(np.float32))
    o.intensity = i0
