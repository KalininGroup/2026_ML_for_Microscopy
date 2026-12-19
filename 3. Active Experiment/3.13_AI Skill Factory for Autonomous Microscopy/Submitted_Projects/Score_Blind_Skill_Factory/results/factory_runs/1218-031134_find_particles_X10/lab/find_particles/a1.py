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
for r in d["rec"]:
    a = r["data"]
    print(r["n"], r["t"], a.shape, r["pix"], "median", np.median(a), "p1/p99", np.percentile(a, [1, 99]))
recs = d["rec"]
big = [r for r in recs if r["n"] == 4096][0]["data"]
cals = [r for r in recs if r["n"] == 1024]
print(len(cals))
b4 = mod._binn(big, 4)
print("b4", b4.shape, np.median(b4))
# save pictures
def save(name, a, lo=0.5, hi=99.5):
    l, h = np.percentile(a, [lo, hi])
    iio.imwrite(LAB + name, (np.clip((a - l) / (h - l), 0, 1) * 255).astype(np.uint8))
save("a1_s%d_b4.png" % seed, b4[128:896, 128:896])
for i, r in enumerate(cals):
    save("a1_s%d_cal%d.png" % (seed, i), r["data"][128:896, 128:896])
# try registrations with several pre-processings
ref = b4[128:896, 128:896]
for i, r in enumerate(cals[1:]):
    mv = r["data"][128:896, 128:896]
    for name, f in (("prep", mod._prep), ("flat+smooth", lambda a: ndi.gaussian_filter(mod._flat(a, 25.0), 1.0)),
                    ("flat+smooth2", lambda a: ndi.gaussian_filter(mod._flat(a, 25.0), 2.0))):
        print(i, name, mod._reg(f(ref), f(mv)))
