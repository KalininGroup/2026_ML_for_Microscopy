import importlib.util, json, math, collections
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
ROOT = "results/factory_runs/1218-024715_find_particles_X5/"
ROT = np.array([[0.108, 0.994], [0.994, -0.108]]); ROT = ROT / np.linalg.norm(ROT[:, 0])
spec = importlib.util.spec_from_file_location("n", ROOT + "loop2/find_particles/try2/skill.py")
n = importlib.util.module_from_spec(spec); spec.loader.exec_module(n)
n.NEEDLE_ELONG_MIN = 1.3
seed = 374
D = json.load(open(LAB + "k1_%d.json" % seed)); px = D["px"]
rel = n._flat(np.load(LAB + "k1_%d_a.npy" % seed))
bl, hf = n._detect(rel, px, False)
ok = [b for b in bl if b["edge"] >= 6 and not b["in_zone"]]
bx = np.array([b["x"] for b in ok]); by = np.array([b["y"] for b in ok])
cat = collections.Counter(); ex = []
for g in D["gt"]:
    if not (20 <= g["d"] <= 60 and g["asp"] >= 3):
        continue
    v = ROT.T @ np.array([g["dx"], g["dy"]]) / px + 511.5
    if not (20 < v[0] < 1004 and 20 < v[1] < 1004):
        continue
    dist = np.hypot(bx - v[0], by - v[1]) * px
    j = int(np.argmin(dist)); tol = 0.5 * g["d"] + 5
    if dist[j] > tol:
        cat["no blob within tol"] += 1
        ex.append(("noblob", round(float(dist[j])), round(g["d"])))
        continue
    b = ok[j]
    if not b["needle"]:
        cat["blob not needle"] += 1
        ex.append(("notneedle", round(b["coh"], 2), round(b["elong_raw"], 2), round(g["d"])))
        continue
    L, d = b["len_nm"], max(b["width_nm"], 1)
    eqd = (1.5 * d * d * L) ** (1 / 3)
    armax = L / max(d - px, 0.5 * px)
    if armax < 3:
        cat["aspect interval fails"] += 1
        ex.append(("asp", round(L), round(d), round(g["d"])))
    elif not (20 <= eqd <= 60):
        cat["eqd out of window"] += 1
        ex.append(("eqd", round(eqd), round(g["d"])))
    else:
        cat["wanted"] += 1
print(seed, dict(cat))
print(ex[:40])
