import pickle, sys, importlib.util
import numpy as np
from scipy import ndimage as ndi
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop1/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def prep2(a, k0=2.5, s1=1.0, s2=1.5):
    c = mod._flat(a)
    sm = ndi.gaussian_filter(c, s1)
    s = 1.4826 * np.median(np.abs(sm - np.median(sm))) + 1e-12
    p = np.clip(-sm / s - k0, 0, 8)
    return ndi.gaussian_filter(p, s2)


seed = int(sys.argv[1])
d = pickle.load(open(LAB + "exp3_seed%d.pkl" % seed, "rb"))
rec = d["rec"]
i512 = [i for i, r in enumerate(rec) if r["n"] == 512 and r["t"] == 0.5]
print("512 idx", i512)
s0, t0, cx, cy = [rec[i] for i in i512[:4]]
S = 0.25 * t0["pix"] * 512
for name, prep in (("old", mod._prep), ("new", prep2)):
    P0 = prep(t0["data"])
    out = []
    for nm, im, pred in (("calx", cx, (0, 0)), ("caly", cy, (0, 0))):
        sh, sc = mod._reg(P0, prep(im["data"]), pred)
        out.append((nm, np.round(sh, 1).tolist(), round(sc, 3)))
    print(name, out, "S px", S / t0["pix"])
    # start vs working
    pc = max(s0["pix"], t0["pix"])
    Sz, pS = mod._resample(s0["data"], s0["pix"], pc)
    Tz, pT = mod._resample(t0["data"], t0["pix"], pc)
    cS = np.array([(Sz.shape[1] - 1) / 2.0, (Sz.shape[0] - 1) / 2.0])
    cT = np.array([(Tz.shape[1] - 1) / 2.0, (Tz.shape[0] - 1) / 2.0])
    sh, sc = mod._reg(prep(Sz), prep(Tz), tuple(cS - cT))
    print(name, "start<->work shift", np.round(np.array(sh) - (cS - cT), 1), "score", round(sc, 3), "common px", pc)
    # tiles
    idx = [i for i, r in enumerate(rec) if r["n"] == 1024]
    R = [prep(mod._bin2(rec[i]["data"])) for i in idx[:4]]
    for a in range(1, len(R)):
        st0 = np.array(rec[idx[0]]["stage"]); st1 = np.array(rec[idx[a]]["stage"])
        sh, sc = mod._reg(R[0], R[a], (0, 0))
        print(name, "tile0 <-", a, "stage diff", np.round(st1 - st0, 0), "shift px (coarse)", np.round(sh, 1), "score", round(sc, 3))
