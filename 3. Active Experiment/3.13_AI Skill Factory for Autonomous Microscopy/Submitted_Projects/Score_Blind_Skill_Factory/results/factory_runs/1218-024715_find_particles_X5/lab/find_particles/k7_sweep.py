"""Sweep the needle footprint-elongation minimum for one seed (frames a and b)."""
import importlib.util, json, sys, math
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
ROOT = "results/factory_runs/1218-024715_find_particles_X5/"
ROT = np.array([[0.108, 0.994], [0.994, -0.108]]); ROT = ROT / np.linalg.norm(ROT[:, 0])
spec = importlib.util.spec_from_file_location("new_fp", ROOT + "loop2/find_particles/try2/skill.py")
new = importlib.util.module_from_spec(spec); spec.loader.exec_module(new)
seed = int(sys.argv[1])
D = json.load(open(LAB + f"k1_{seed}.json")); px = D["px"]; prm = D["params"]
gd = np.array([g["d"] for g in D["gt"]]); ga = np.array([g["asp"] for g in D["gt"]])
xy = np.array([ROT.T @ np.array([g["dx"], g["dy"]]) for g in D["gt"]]) / px + 511.5
lo, hi = prm["size_nm"]; alo, ahi = prm["aspect"]
want = (gd >= lo) & (gd <= hi) & (ga >= alo) & (ga <= ahi)
inside = (xy[:, 0] > 10) & (xy[:, 0] < 1014) & (xy[:, 1] > 10) & (xy[:, 1] < 1014)
wi = np.where(want & inside)[0]
for tag in ("a",):
    rel = new._flat(np.load(LAB + f"k1_{seed}_{tag}.npy"))
    for em in (1.0, 1.2, 1.3, 1.4):
        new.NEEDLE_ELONG_MIN = em
        for cc in (0.5,):
            new.COH_CLASS = cc
            blobs, hf = new._detect(rel, px, alo < 2.0)
            ok = [b for b in blobs if b["edge"] >= 6 and not b["in_zone"]]
            wanted = [b for b in ok if new._wanted(b, prm["size_nm"], prm["aspect"], px) and 14 < b["x"] < 1010 and 14 < b["y"] < 1010]
            used = set(); tp = 0
            for b in wanted:
                for j in wi:
                    if j in used:
                        continue
                    if math.hypot(b["x"] - xy[j, 0], b["y"] - xy[j, 1]) * px <= 0.5 * gd[j] + 5:
                        used.add(j); tp += 1
                        break
            prec = tp / max(len(wanted), 1); rec = tp / max(len(wi), 1)
            print("seed %d frame %s elong_min %.1f coh %.2f tp %d found %d true %d prec %.2f rec %.2f f1 %.2f" % (
                seed, tag, em, cc, tp, len(wanted), len(wi), prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)))
