import sys, pickle, importlib.util
import numpy as np
from scipy import ndimage as ndi
sys.path.insert(0, "results/factory_runs/1218-031134_find_particles_X10/lab/find_particles")
import replay
spec = importlib.util.spec_from_file_location("skill_try", replay.SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
for seed in (270, 2, 226):
    d = pickle.load(open(replay.LAB + "exp3_seed%d.pkl" % seed, "rb"))
    print("seed", seed)
    for i, r in enumerate(d["rec"]):
        a = r["data"].astype(float)
        if r["n"] == 1024:
            a = mod._bin2(a)
            tag = "bin2(1024)"
        else:
            tag = "%d" % r["n"]
        c = mod._flat(a)
        sm = ndi.gaussian_filter(c, 1.0)
        hp = c - ndi.gaussian_filter(c, 3.0)
        s_hp = 1.4826 * np.median(np.abs(hp - np.median(hp)))
        s_sm = 1.4826 * np.median(np.abs(sm - np.median(sm)))
        # tail: fraction of pixels below -5 sigma of sm
        tail = float((sm < -5 * s_sm).mean())
        print(" %2d %-11s t=%.1f pix=%.2f mean=%8.0f  noise(hp)=%.4f noise(sm)=%.4f  frac<-5s=%.5f  min(sm)=%.3f" % (
            i, tag, r["t"], r["pix"] * (2 if r["n"] == 1024 else 1), a.mean(), s_hp, s_sm, tail, sm.min()))
        if i > 12:
            break
