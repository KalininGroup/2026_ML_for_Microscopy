import pickle, sys, importlib.util
import numpy as np
from scipy import ndimage as ndi
import imageio.v3 as iio

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "e6_seed%d.pkl" % seed, "rb"))
recs = d["rec"]
big = [r for r in recs if r["n"] == 4096][0]["data"]
cals = [r for r in recs if r["n"] == 1024]
b4 = mod._binn(big, 4)
for name, a in (("b4", b4), ("s0", cals[0]["data"]), ("cal1", cals[1]["data"]), ("cal2", cals[2]["data"])):
    med = np.median(a)
    print(name, a.shape, "min", a.min(), "frac<0.7med", (a < 0.7 * med).mean(), "frac<0.9med", (a < 0.9 * med).mean(),
          "std/med", a.std() / med, "mad-sigma/med", 1.4826 * np.median(np.abs(a - med)) / med)
# full-size cal1 picture
a = cals[1]["data"]
l, h = np.percentile(a, [0.1, 99.9])
iio.imwrite(LAB + "a2_s%d_cal1_full.png" % seed, (np.clip((a - l) / (h - l), 0, 1) * 255).astype(np.uint8))
# smoothed
sm = ndi.gaussian_filter(a, 2.0)
l, h = np.percentile(sm, [0.1, 99.9])
iio.imwrite(LAB + "a2_s%d_cal1_sm.png" % seed, (np.clip((sm - l) / (h - l), 0, 1) * 255).astype(np.uint8))
sm = ndi.gaussian_filter(b4, 2.0)
l, h = np.percentile(sm, [0.1, 99.9])
iio.imwrite(LAB + "a2_s%d_b4_sm.png" % seed, (np.clip((sm - l) / (h - l), 0, 1) * 255).astype(np.uint8))
