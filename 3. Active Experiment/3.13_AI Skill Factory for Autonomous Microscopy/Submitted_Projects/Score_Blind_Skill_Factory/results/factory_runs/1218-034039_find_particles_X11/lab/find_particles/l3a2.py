import importlib.util, time
import numpy as np
from scipy import ndimage as ndi
LAB = "<repo>/results/factory_runs/1218-034039_find_particles_X11/lab/find_particles/"
spec = importlib.util.spec_from_file_location("sk3", "<repo>/results/factory_runs/1218-034039_find_particles_X11/loop3/find_particles/try0/skill.py")
S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
d = np.load(LAB + "l3e1_seed204.npz")
px = 2.70465353
for nm in ["skill", "less1500", "more1500", "zero"]:
    im = d["t11_" + nm]
    t = time.time()
    lit = S._lit_mask(im)
    g = ndi.gaussian_filter(S._prep(im), 1.5)
    gl = g[lit]
    sg = 1.4826 * np.median(np.abs(gl - np.median(gl)))
    out = []
    for k in (4.0, 5.0):
        lab, n = ndi.label((g < -k * sg) & lit)
        ar = np.bincount(lab.ravel())[1:]
        out.append((k, int((ar >= 6).sum()), int((ar >= 12).sum())))
    t1 = time.time() - t
    dets, info = S._detect(im, px, 10.0)
    sel = 0
    ds = []
    for dd in dets:
        if dd["cut"]:
            continue
        de, asp, kind = S._measure(dd, px)
        ds.append(de)
        if 8.5 <= de <= 34.5 and 0.75 <= asp <= 1.84 and not (dd["area"] >= 30 and dd["solidity"] < 0.7):
            sel += 1
    print(nm, "blobs(k,>=6px,>=12px)", out, "t %.1f" % t1, "n comps", len(dets), "in-window", sel, "d pct", np.percentile(ds, [10, 50, 90]).round(1))
