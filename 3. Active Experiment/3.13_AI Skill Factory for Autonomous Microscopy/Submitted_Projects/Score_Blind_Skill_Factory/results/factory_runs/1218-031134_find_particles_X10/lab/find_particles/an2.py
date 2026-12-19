import pickle, sys, importlib.util
import numpy as np
ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_try", ROOT + "loop1/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
seed = int(sys.argv[1])
d = pickle.load(open(LAB + "exp3_seed%d.pkl" % seed, "rb"))
rec = d["rec"]
tr = np.array([[p["x"], p["y"]] for p in d["particles"]])
tre = np.array([p["eqd"] for p in d["particles"]])
x0 = np.array(d["truth"]["centre_nm"])
idx = [i for i, r in enumerate(rec) if r["n"] == 1024]
print("n truth", len(tr))
res = []
for i in idx[:int(sys.argv[2]) if len(sys.argv) > 2 else 4]:
    r = rec[i]
    ds, sig = mod._detect(r["data"].astype(float), r["pix"], 20.0)
    ds = [o for o in ds if o["area"] > 25]
    ds.sort(key=lambda o: -o["area"])
    ds = ds[:60]
    v = np.array([[(o["x"] - 511.5) * r["pix"], (o["y"] - 511.5) * r["pix"]] for o in ds])
    cen = np.array(r["stage"])
    best = (0, None)
    for mir in (1, -1):
        for th in np.arange(0, 360, 1.0):
            t = np.deg2rad(th)
            M = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]) @ np.diag([1, mir])
            w = v @ M.T
            # truth nearby the stage centre only
            sel = np.all(np.abs(tr - cen) < 2600, axis=1)
            T = tr[sel]
            diffs = (T[None, :, :] - w[:, None, :]).reshape(-1, 2) - cen
            m = np.all(np.abs(diffs) < 400, axis=1)
            if m.sum() == 0:
                continue
            H, xe, ye = np.histogram2d(diffs[m, 0], diffs[m, 1], bins=[40, 40], range=[[-400, 400], [-400, 400]])
            k = H.max()
            if k > best[0]:
                a, b = np.unravel_index(H.argmax(), H.shape)
                best = (k, (mir, th, (xe[a] + xe[a + 1]) / 2, (ye[b] + ye[b + 1]) / 2))
    print("tile", i, "stage", np.round(cen, 1), "ndet", len(ds), "best votes", best[0], "mir/theta/tx/ty", best[1])
