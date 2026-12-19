import pickle, sys, importlib.util, math
import numpy as np
from scipy import ndimage as ndi

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop1/find_particles/try2/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def lowprep(a, s1=4.0, s2=60.0):
    a = np.asarray(a, dtype=np.float32)
    bg = ndi.gaussian_filter(a, s2, mode="nearest")
    return ndi.gaussian_filter(a / bg - 1.0, s1) - ndi.gaussian_filter(a / bg - 1.0, s2)


for seed in [int(s) for s in sys.argv[1:]]:
    d = pickle.load(open(LAB + "e6_seed%d.pkl" % seed, "rb"))
    recs = d["rec"]
    big = [r for r in recs if r["n"] == 4096][0]["data"]
    cals = [r for r in recs if r["n"] == 1024]
    b4 = mod._binn(big, 4)
    for s1 in (3.0, 6.0):
        ref = lowprep(b4, s1)[128:896, 128:896]
        shs = []
        for r in cals[1:]:
            sh, sc = mod._reg(ref, lowprep(r["data"], s1)[128:896, 128:896])
            shs.append((sh, sc))
        print(seed, "s1", s1, [(tuple(round(v, 1) for v in s[0]), round(s[1], 3)) for s in shs])
        Sg = np.array([shs[0][0], shs[1][0]]).T / 1000.0
        U, sv, Vt = np.linalg.svd(np.linalg.inv(Sg))
        Q = U @ Vt
        print("  gains", [round(float(np.hypot(*Sg[:, i]) * 7.9192), 3) for i in range(2)], "rot", math.degrees(math.atan2(Q[1, 0], Q[0, 0])),
              "det", np.linalg.det(Q), "skew",
              math.degrees(math.asin(float(Sg[:, 0] @ Sg[:, 1] / np.hypot(*Sg[:, 0]) / np.hypot(*Sg[:, 1])))))
