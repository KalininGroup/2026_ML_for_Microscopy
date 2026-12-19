import importlib.util, json, sys, math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
ROOT = "results/factory_runs/1218-024715_find_particles_X5/"
ROT = np.array([[0.108, 0.994], [0.994, -0.108]]); ROT = ROT / np.linalg.norm(ROT[:, 0])
spec = importlib.util.spec_from_file_location("new_fp", ROOT + "loop2/find_particles/try2/skill.py")
new = importlib.util.module_from_spec(spec); spec.loader.exec_module(new)
seed = int(sys.argv[1]); x0, y0, S = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
D = json.load(open(LAB + f"k1_{seed}.json")); px = D["px"]; prm = D["params"]
d = np.load(LAB + f"k1_{seed}_a.npy"); rel = new._flat(d)
blobs, hf = new._detect(rel, px, prm["aspect"][0] < 2.0)
fig, ax = plt.subplots(1, 1, figsize=(10, 10))
ax.imshow(rel[y0:y0 + S, x0:x0 + S], cmap="gray", vmin=-0.06, vmax=0.06, extent=(x0, x0 + S, y0 + S, y0))
lo, hi = prm["size_nm"]; alo, ahi = prm["aspect"]
for g in D["gt"]:
    v = ROT.T @ np.array([g["dx"], g["dy"]]) / px + 511.5
    if x0 <= v[0] < x0 + S and y0 <= v[1] < y0 + S:
        w = lo <= g["d"] <= hi and alo <= g["asp"] <= ahi
        col = {"MgO cube": "cyan", "Au sphere": "yellow", "ZnO rod": "lime"}[g["raw"]["population"]]
        ax.add_patch(plt.Circle((v[0], v[1]), 0.5 * g["d"] / px + 3, fill=False, ec=col, lw=2.0 if w else 0.6))
for b in blobs:
    if x0 <= b["x"] < x0 + S and y0 <= b["y"] < y0 + S:
        wnt = new._wanted(b, prm["size_nm"], prm["aspect"], px)
        ax.plot(b["x"], b["y"], "x" if wnt else ".", color="red" if wnt else "orange", ms=7)
        ax.text(b["x"] + 3, b["y"] - 3, "%.2f" % b["coh"], color="magenta", fontsize=6)
ax.set_title("seed %d: circles = truth (cyan cube, yellow Au, green rod; thick = wanted); x = returned, . = other blob; number = coh" % seed, fontsize=8)
fig.tight_layout(); fig.savefig(LAB + f"k6_view_{seed}.png", dpi=80)
