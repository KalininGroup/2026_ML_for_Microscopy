"""m5: measured blob length / width / eqd vs true rods, using the try0 detector on the saved start-view frames."""
import importlib.util, json, sys, math
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
spec = importlib.util.spec_from_file_location("skill_fp", "results/factory_runs/1218-024715_find_particles_X5/loop3/find_particles/try0/skill.py")
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
ROT = np.array([[0.108, 0.994], [0.994, -0.108]]); ROT = ROT / np.linalg.norm(ROT[:, 0])
rows = []
for seed in (401, 210):
    D = json.load(open(LAB + f"m3_{seed}.json")); px = D["px"]
    rel = mod._flat(np.load(LAB + f"m3_{seed}_a.npy"))
    bl, hf = mod._detect(rel, px, False)
    bl = [b for b in bl if b["edge"] >= 6 and not b["in_zone"]]
    bx = np.array([b["x"] for b in bl]); by = np.array([b["y"] for b in bl])
    for g in D["gt"]:
        if g["pop"] != "ZnO rod":
            continue
        v = ROT.T @ np.array([g["dx"], g["dy"]]) / px + 511.5
        if not (30 < v[0] < 994 and 30 < v[1] < 994):
            continue
        dist = np.hypot(bx - v[0], by - v[1]) * px
        j = int(np.argmin(dist))
        if dist[j] > 0.5 * g["d"] + 5:
            rows.append((seed, g["d"], g["size"]["L"], g["size"]["d"], None))
            continue
        b = bl[j]
        eqd = (1.5 * max(b["width_nm"], 1) ** 2 * b["len_nm"]) ** (1 / 3)
        rows.append((seed, g["d"], g["size"]["L"], g["size"]["d"], (b["len_nm"], b["width_nm"], eqd, b["d_area_nm"], b["coh"], b["elong_raw"], b["needle"], b["area_px"])))
# summary
for seed in (401, 210):
    r = [x for x in rows if x[0] == seed]
    print("seed", seed, "n rods in frame", len(r), "no blob", sum(1 for x in r if x[4] is None))
    for lo, hi in ((10, 20), (20, 30), (30, 40), (40, 50), (50, 70), (70, 100)):
        s = [x for x in r if lo <= x[1] < hi and x[4] is not None]
        n = sum(1 for x in r if lo <= x[1] < hi)
        if not s:
            print("  eqd %d-%d: n=%d detected 0" % (lo, hi, n)); continue
        Lm = np.array([x[4][0] for x in s]); wm = np.array([x[4][1] for x in s]); em = np.array([x[4][2] for x in s])
        Lt = np.array([x[2] for x in s]); wt = np.array([x[3] for x in s]); et = np.array([x[1] for x in s])
        nd = np.mean([x[4][6] for x in s])
        print("  eqd %d-%d: n=%d detected %d needle-frac %.2f | L meas/true %.2f  w meas/true %.2f (w_meas-w_true %.1f nm) eqd meas/true %.2f (sd %.2f) | area-d/true w %.2f"
              % (lo, hi, n, len(s), nd, np.median(Lm / Lt), np.median(wm / wt), np.median(wm - wt), np.median(em / et), np.std(em / et), np.median(np.array([x[4][3] for x in s]) / wt)))
