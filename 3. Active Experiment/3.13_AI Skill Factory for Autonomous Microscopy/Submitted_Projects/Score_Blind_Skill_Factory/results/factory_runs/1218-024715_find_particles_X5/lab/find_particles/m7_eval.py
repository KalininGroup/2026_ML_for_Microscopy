"""m7: single-frame precision / recall of the old (try0) vs new (try1) needle rules, for three size windows."""
import importlib.util, json, sys, math
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
R = "results/factory_runs/1218-024715_find_particles_X5/"
def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod
old = load(R + "loop3/find_particles/try0/skill.py", "old")
new = load(R + "loop3/find_particles/try1/skill.py", "new")
ROT = np.array([[0.108, 0.994], [0.994, -0.108]]); ROT = ROT / np.linalg.norm(ROT[:, 0])
aspect = (3.0, 50.0)
for seed in [int(s) for s in sys.argv[1:]]:
    D = json.load(open(LAB + f"m3_{seed}.json")); px = D["px"]
    rel = new._flat(np.load(LAB + f"m3_{seed}_a.npy"))
    bn, _ = new._detect(rel, px, False)
    bo, _ = old._detect(rel, px, False)
    k_cal, n_cal = new._calibrate_profile(bn, px)
    print("seed", seed, "k_cal", k_cal, "n", n_cal, "blobs old/new", len(bo), len(bn), "needles old/new", sum(b["needle"] for b in bo), sum(b["needle"] for b in bn))
    # truth in frame pixels
    tr = []
    for g in D["gt"]:
        v = ROT.T @ np.array([g["dx"], g["dy"]]) / px + 511.5
        if 30 < v[0] < 994 and 30 < v[1] < 994:
            tr.append((v[0], v[1], g))
    for size in ((10, 30), (20, 60), (40, 120)):
        want = [(x, y, g) for x, y, g in tr if size[0] <= g["d"] <= size[1] and aspect[0] <= g["asp"] <= aspect[1]]
        line = "  size %s true %d |" % (size, len(want))
        for name, mod, bl, kc in (("old", old, bo, None), ("new", new, bn, k_cal)):
            f = []
            for b in bl:
                if b["edge"] < 6 or b["in_zone"]:
                    continue
                if (mod.__name__ == "new" and mod._wanted(b, size, aspect, px, kc)) or (mod.__name__ == "old" and mod._wanted(b, size, aspect, px)):
                    f.append((b["x"], b["y"], b["d_area_nm"], b["edge"]))
            f.sort(key=lambda q: -q[3])
            acc = []
            for q in f:
                tol = 0.5 * q[2] + 4.0
                if all(math.hypot(q[0] - a[0], q[1] - a[1]) * px > tol for a in acc):
                    acc.append(q)
            used = set(); tp = 0
            for q in acc:
                for i, (x, y, g) in enumerate(want):
                    if i not in used and math.hypot(x - q[0], y - q[1]) * px <= 0.5 * g["d"] + 5:
                        used.add(i); tp += 1; break
            pr = tp / len(acc) if acc else 0; rc = tp / len(want) if want else 1
            f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0
            line += " %s: found %d tp %d P %.2f R %.2f F1 %.2f |" % (name, len(acc), tp, pr, rc, f1)
        print(line)
