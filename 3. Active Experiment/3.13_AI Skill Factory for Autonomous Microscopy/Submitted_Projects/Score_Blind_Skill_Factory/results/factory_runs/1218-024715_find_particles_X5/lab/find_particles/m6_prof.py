"""m6: profile-based width / length of rods vs truth (offline, on saved frames)."""
import importlib.util, json, sys, math
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_fp", "results/factory_runs/1218-024715_find_particles_X5/loop3/find_particles/try1/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
ROT = np.array([[0.108, 0.994], [0.994, -0.108]]); ROT = ROT / np.linalg.norm(ROT[:, 0])
for seed in [int(s) for s in sys.argv[1:]]:
    D = json.load(open(LAB + f"m3_{seed}.json")); px = D["px"]
    rel = mod._flat(np.load(LAB + f"m3_{seed}_a.npy"))
    bl, hf = mod._detect(rel, px, False)
    bl = [b for b in bl if b["edge"] >= 6 and not b["in_zone"]]
    bx = np.array([b["x"] for b in bl]); by = np.array([b["y"] for b in bl])
    print("seed", seed, "blobs", len(bl), "with prof", sum(1 for b in bl if b["prof"] is not None))
    rows = []
    for g in D["gt"]:
        if g["pop"] != "ZnO rod":
            continue
        v = ROT.T @ np.array([g["dx"], g["dy"]]) / px + 511.5
        if not (30 < v[0] < 994 and 30 < v[1] < 994):
            continue
        dist = np.hypot(bx - v[0], by - v[1]) * px
        # all blobs within tolerance
        cand = [bl[j] for j in np.argsort(dist)[:4] if dist[j] <= 0.5 * g["d"] + 5 + 10]
        cand = [b for b in cand if b["prof"] is not None]
        if not cand:
            rows.append((g, None)); continue
        # take the one with the best centre match
        b = min(cand, key=lambda q: math.hypot(q["x"] - v[0], q["y"] - v[1]))
        p = b["prof"]
        w, L = p["w"] * px, p["L"] * px
        rows.append((g, (w, L, (1.5 * w * w * L) ** (1 / 3), (b["x"] + p["du"] * p["ux"] + p["dv"] * p["vx"] - v[0]) * px, (b["y"] + p["du"] * p["uy"] + p["dv"] * p["vy"] - v[1]) * px,
                         math.hypot(b["x"] - v[0], b["y"] - v[1]) * px)))
    for lo, hi in ((10, 20), (20, 30), (30, 40), (40, 50), (50, 70), (70, 120)):
        s = [(g, r) for g, r in rows if lo <= g["d"] < hi]
        ok = [(g, r) for g, r in s if r is not None]
        if not ok:
            print("  eqd %d-%d: n=%d, with profile 0" % (lo, hi, len(s))); continue
        wt = np.array([g["size"]["d"] for g, r in ok]); Lt = np.array([g["size"]["L"] for g, r in ok]); et = np.array([g["d"] for g, r in ok])
        wm = np.array([r[0] for g, r in ok]); Lm = np.array([r[1] for g, r in ok]); em = np.array([r[2] for g, r in ok])
        pe = np.array([math.hypot(r[3], r[4]) for g, r in ok]); pe0 = np.array([r[5] for g, r in ok])
        print("  eqd %d-%d: n=%d with prof %d | w meas/true %.2f (sd %.2f) | L meas/true %.2f (sd %.2f) | eqd meas/true %.2f (sd %.2f) | pos err refined %.1f vs centroid %.1f nm"
              % (lo, hi, len(s), len(ok), np.median(wm / wt), np.std(wm / wt), np.median(Lm / Lt), np.std(Lm / Lt), np.median(em / et), np.std(em / et), np.median(pe), np.median(pe0)))
