import importlib.util, time
import numpy as np
LAB = "results/factory_runs/1218-025215_find_particles_X7/lab/find_particles/"
SKILL = "results/factory_runs/1218-025215_find_particles_X7/loop1/find_particles/try1/skill.py"
spec = importlib.util.spec_from_file_location("sk_try", SKILL)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
d = np.load(LAB + "exp4_seed83.npz")
b0, b1 = mod._reg_image(d["b0"]), mod._reg_image(d["b1x"])
t0 = time.time()
print("pair (expect -22.3,-221.7)", mod._pair_shift(b0, b1, np.array([0.0, -150.0])), time.time() - t0)
print("pair far pred", mod._pair_shift(b0, b1, np.array([60.0, -300.0])))
print("pair wrong (flip)", mod._pair_shift(b0, b1[::-1, :].copy(), np.array([0.0, -150.0])))
e = np.load(LAB + "exp5_seed83.npz")
for k in ("t04", "t16"):
    t0 = time.time()
    dets, sig = mod._detect(e[k], 2.09005593, 10.0)
    print(k, "n dets", len(dets), "sig", sig, "time", time.time() - t0)
    arr = np.array([[x["eq"], x["aspect"]] for x in dets if not x["edge"]])
    print("  eq percentiles", np.percentile(arr[:, 0], [10, 50, 90]), "aspect pct", np.percentile(arr[:, 1], [10, 50, 90]))
