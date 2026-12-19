import importlib.util, json, sys, math, collections
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
ROOT = "results/factory_runs/1218-024715_find_particles_X5/"
ROT = np.array([[0.108, 0.994], [0.994, -0.108]]); ROT = ROT / np.linalg.norm(ROT[:, 0])
spec = importlib.util.spec_from_file_location("n", ROOT + "loop2/find_particles/try2/skill.py")
n = importlib.util.module_from_spec(spec); spec.loader.exec_module(n)
seed = int(sys.argv[1])
D = json.load(open(LAB + "k1_%d.json" % seed)); px = D["px"]; prm = D["params"]
gd = np.array([g["d"] for g in D["gt"]]); ga = np.array([g["asp"] for g in D["gt"]])
pops = [g["raw"]["population"] for g in D["gt"]]
xy = np.array([ROT.T @ np.array([g["dx"], g["dy"]]) for g in D["gt"]]) / px + 511.5
lo, hi = prm["size_nm"]; alo, ahi = prm["aspect"]
want = (gd >= lo) & (gd <= hi) & (ga >= alo) & (ga <= ahi)
rel = n._flat(np.load(LAB + "k1_%d_a.npy" % seed))
bl, hf = n._detect(rel, px, alo < 2.0)
ok = [b for b in bl if b["edge"] >= 6 and not b["in_zone"] and 14 < b["x"] < 1010 and 14 < b["y"] < 1010]
wanted = [b for b in ok if n._wanted(b, prm["size_nm"], prm["aspect"], px)]
cls = collections.Counter(); feats = collections.defaultdict(list)
for b in wanted:
    dist = np.hypot(xy[:, 0] - b["x"], xy[:, 1] - b["y"]) * px
    j = int(np.argmin(dist - (0.5 * gd + 5)))
    tol = 0.5 * gd[j] + 5
    if dist[j] <= tol and want[j]:
        key = "TP"
    elif dist[j] <= max(tol, 15):
        key = "other:" + pops[j] + (" size_out(d=%d)" % (10 * round(gd[j] / 10)) if not (lo <= gd[j] <= hi) else "") + (" asp_out" if not (alo <= ga[j] <= ahi) else "")
    else:
        key = "no_particle"
    cls[key] += 1
    feats[key.split(" ")[0]].append((b["d_area_nm"], b["coh"], b["elong_raw"], b["area_px"], b["strength"]))
print("wanted blobs", len(wanted), "truth wanted in frame", int((want & (xy[:, 0] > 14) & (xy[:, 0] < 1010) & (xy[:, 1] > 14) & (xy[:, 1] < 1010)).sum()))
for k, v in sorted(cls.items(), key=lambda kv: -kv[1]):
    print("  %-40s %3d" % (k, v))
for k, v in feats.items():
    a = np.array(v)
    print(k, "n", len(a), "d_area p10/50/90", np.round(np.percentile(a[:, 0], [10, 50, 90]), 1), "coh", np.round(np.percentile(a[:, 1], [10, 50, 90]), 2),
          "elong", np.round(np.percentile(a[:, 2], [10, 50, 90]), 2), "area", np.round(np.percentile(a[:, 3], [10, 50, 90]), 0), "strength", np.round(np.percentile(a[:, 4], [10, 50, 90]), 0))
# recall
wi = np.where(want & (xy[:, 0] > 14) & (xy[:, 0] < 1010) & (xy[:, 1] > 14) & (xy[:, 1] < 1010))[0]
anyb = sum(1 for j in wi if any(math.hypot(b["x"] - xy[j, 0], b["y"] - xy[j, 1]) * px <= 0.5 * gd[j] + 5 for b in ok))
wb = sum(1 for j in wi if any(math.hypot(b["x"] - xy[j, 0], b["y"] - xy[j, 1]) * px <= 0.5 * gd[j] + 5 for b in wanted))
print("truth wanted", len(wi), "with any blob", anyb, "with wanted blob", wb)
