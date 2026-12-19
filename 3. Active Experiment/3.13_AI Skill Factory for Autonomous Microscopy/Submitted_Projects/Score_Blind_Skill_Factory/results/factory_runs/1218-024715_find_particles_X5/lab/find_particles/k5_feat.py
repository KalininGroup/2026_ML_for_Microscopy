import importlib.util, json, sys, math, collections
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
ROOT = "results/factory_runs/1218-024715_find_particles_X5/"
ROT = np.array([[0.108, 0.994], [0.994, -0.108]]); ROT = ROT / np.linalg.norm(ROT[:, 0])
spec = importlib.util.spec_from_file_location("new_fp", ROOT + "loop2/find_particles/try2/skill.py")
new = importlib.util.module_from_spec(spec); spec.loader.exec_module(new)

rows = []
rods_missing = []
for seed in (363, 374, 58):
    D = json.load(open(LAB + f"k1_{seed}.json")); px = D["px"]; prm = D["params"]
    d = np.load(LAB + f"k1_{seed}_a.npy"); rel = new._flat(d)
    blobs, hf = new._detect(rel, px, True)
    ok = [b for b in blobs if b["edge"] >= 6 and not b["in_zone"]]
    bx = np.array([b["x"] for b in ok]); by = np.array([b["y"] for b in ok])
    for g in D["gt"]:
        v = ROT.T @ np.array([g["dx"], g["dy"]]) / px + 511.5
        if not (20 < v[0] < 1004 and 20 < v[1] < 1004):
            continue
        dist = np.hypot(bx - v[0], by - v[1]) * px
        j = int(np.argmin(dist))
        tol = 0.5 * g["d"] + 5
        pop = g["raw"]["population"]
        if dist[j] <= tol:
            b = ok[j]
            rows.append((seed, pop, g["d"], g["asp"], b["coh"], b["elong_raw"], b["len_nm"], b["width_nm"], b["d_area_nm"], b["area_px"], b["strength"]))
        elif pop == "ZnO rod" and 20 <= g["d"] <= 60:
            rods_missing.append((seed, g["d"], g["asp"], dist[j], tol))
rows_a = np.array([r[2:] for r in rows], float); pops = np.array([r[1] for r in rows])
print("matched truth->blob:", collections.Counter(pops))
names = ["d", "asp", "coh", "elong_raw", "len", "width", "d_area", "area_px", "strength"]
for p in ("MgO cube", "Au sphere", "ZnO rod"):
    s = pops == p
    print(p, s.sum())
    for k in (2, 3, 4, 5, 6, 7):
        print("   %-9s pct10/25/50/75/90 %s" % (names[k], np.round(np.percentile(rows_a[s, k], [10, 25, 50, 75, 90]), 2)))
# in the size range wanted for compact particles (cube/sphere eqd 20..60 or so) vs rods 20..60
for lo, hi in ((10, 20), (20, 40), (40, 60), (60, 120)):
    for p in ("MgO cube", "ZnO rod"):
        s = (pops == p) & (rows_a[:, 0] >= lo) & (rows_a[:, 0] < hi)
        if s.sum() > 3:
            print("%s d %d-%d n=%d coh p10/50/90 %s  elong_raw %s" % (p, lo, hi, s.sum(), np.round(np.percentile(rows_a[s, 2], [10, 50, 90]), 2),
                  np.round(np.percentile(rows_a[s, 3], [10, 50, 90]), 2)))
# estimated eqd for rods vs truth
s = pops == "ZnO rod"
L = rows_a[s, 4]; Wd = np.maximum(rows_a[s, 5], 1.0)
est = (1.5 * Wd * Wd * L) ** (1 / 3)
print("rod est eqd / true d percentiles", np.round(np.percentile(est / rows_a[s, 0], [10, 25, 50, 75, 90]), 2))
print("rod len/width est aspect percentiles", np.round(np.percentile(L / Wd, [10, 25, 50, 75, 90]), 2), "true", np.round(np.percentile(rows_a[s, 1], [10, 50, 90]), 2))
print("missing wanted-size rods (no blob within tol): n", len(rods_missing), "d pct", np.round(np.percentile([r[1] for r in rods_missing], [10, 50, 90]), 1),
      "asp pct", np.round(np.percentile([r[2] for r in rods_missing], [10, 50, 90]), 1))
