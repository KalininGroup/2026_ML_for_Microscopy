import importlib.util
import numpy as np
LAB = "<repo>/results/factory_runs/1218-024655_find_particles_X4/lab/find_particles/"
spec = importlib.util.spec_from_file_location("t1", "<repo>/results/factory_runs/1218-024655_find_particles_X4/loop3/find_particles/try1/skill.py")
t1 = importlib.util.module_from_spec(spec); spec.loader.exec_module(t1)
for tag in ("e03", "e10"):
    for seed in (432, 86, 329):
        z = np.load(LAB + "focus_%d.npz" % seed)
        offs = z["offs"].astype(float); tf = float(z["true_focus_um"]); st = z[tag]
        sel = (offs >= -3) & (offs <= 3)
        vs = [t1._lag_cov(d) for d in st[sel]]
        f, br = t1._focus_from_scan(offs[sel], vs)
        print(tag, seed, "true %.2f found %.2f err %.2f bracketed %s" % (tf, f, f - tf, br))
