import importlib.util, pickle, time
import numpy as np

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try2", ROOT + "loop3/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
d = pickle.load(open(LAB + "l3_seed65.pkl", "rb"))
img = d["rec"][0]["data"].astype(float)
pix = d["out"]["pixel_nm"]
t0 = time.time()
c = mod._flat(img, pix)
t1 = time.time()
ds = mod._detect_outline(img, pix)
t2 = time.time()
print("flat %.2f s, detect_outline total %.2f s (incl. its own flat), n objects %d" % (t1 - t0, t2 - t1, len(ds)))
t3 = time.time()
ds2, s = mod._detect(img, pix, 8.0, 3.0)
print("old blob detector %.2f s, n %d" % (time.time() - t3, len(ds2)))
