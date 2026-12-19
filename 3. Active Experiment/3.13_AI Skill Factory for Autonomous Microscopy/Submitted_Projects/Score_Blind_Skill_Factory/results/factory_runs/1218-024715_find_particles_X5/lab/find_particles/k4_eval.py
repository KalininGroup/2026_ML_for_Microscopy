"""Offline per-frame F1 (in-frame truth, no dedupe) for the old and the new detector on the k1 frames."""
import importlib.util, json, sys, math, collections
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
ROOT = "results/factory_runs/1218-024715_find_particles_X5/"
ROT = np.array([[0.108, 0.994], [0.994, -0.108]]); ROT = ROT / np.linalg.norm(ROT[:, 0])


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


old = load(ROOT + "loop2/find_particles/try1/skill.py", "old_fp")
new = load(ROOT + "loop2/find_particles/try2/skill.py", "new_fp")


def evaluate(mod, seed, coh_class=None, kthr=None, tag="a"):
    D = json.load(open(LAB + f"k1_{seed}.json")); px = D["px"]; prm = D["params"]
    gd = np.array([g["d"] for g in D["gt"]]); ga = np.array([g["asp"] for g in D["gt"]])
    xy = np.array([ROT.T @ np.array([g["dx"], g["dy"]]) for g in D["gt"]]) / px + 511.5
    lo, hi = prm["size_nm"]; alo, ahi = prm["aspect"]
    want = (gd >= lo) & (gd <= hi) & (ga >= alo) & (ga <= ahi)
    inside = (xy[:, 0] > 10) & (xy[:, 0] < 1014) & (xy[:, 1] > 10) & (xy[:, 1] < 1014)
    if coh_class is not None:
        mod.COH_CLASS = coh_class
    if kthr is not None:
        mod.K_THRESHOLD = kthr
    d = np.load(LAB + f"k1_{seed}_{tag}.npy")
    rel = mod._flat(d)
    round_like = alo < 2.0
    blobs, hf = mod._detect(rel, px, round_like)
    ok = [b for b in blobs if b["edge"] >= mod.EDGE_MARGIN_PX and not b["in_zone"]]
    wanted = [b for b in ok if mod._wanted(b, prm["size_nm"], prm["aspect"], px)]
    # dedupe not needed in one frame
    used = set(); tp = 0
    wi = np.where(want & inside)[0]
    for b in wanted:
        if not (14 < b["x"] < 1010 and 14 < b["y"] < 1010):
            continue
        for j in wi:
            if j in used:
                continue
            if math.hypot(b["x"] - xy[j, 0], b["y"] - xy[j, 1]) * px <= 0.5 * gd[j] + 5:
                used.add(j); tp += 1
                break
    nf = sum(1 for b in wanted if 14 < b["x"] < 1010 and 14 < b["y"] < 1010)
    nt = len(wi)
    prec = tp / max(nf, 1); rec = tp / max(nt, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return tp, nf, nt, prec, rec, f1


for seed in (363, 374, 58):
    r = evaluate(old, seed)
    print("seed %d OLD  tp %d found %d true %d  prec %.2f rec %.2f f1 %.2f" % ((seed,) + r))
    for cc in (0.40, 0.50, 0.60):
        for tag in ("a", "b"):
            r = evaluate(new, seed, coh_class=cc, tag=tag)
            print("seed %d NEW frame %s coh_class %.2f tp %d found %d true %d  prec %.2f rec %.2f f1 %.2f" % ((seed, tag, cc) + r))
