"""n2: compare profile / footprint sizes of needle blobs with the truth rods (development only)."""
import json, math, sys
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
PX = 2.93603396
rows = []
for seed in [int(s) for s in sys.argv[1:]]:
    D = json.load(open(LAB + f"n1_{seed}.json"))
    gt = [g for g in D["gt"] if g["raw"].get("population") == "ZnO rod"]
    gx = np.array([g["x"] for g in gt]); gy = np.array([g["y"] for g in gt])
    k_cal = D["out"]["profile_scale_vs_footprint"]
    for b in D["blobs"]:
        if b.get("pw") is None or not b["needle"] or not b["edge_ok"] or b["in_zone"]:
            continue
        d = np.hypot(gx - b["x"], gy - b["y"])
        j = int(np.argmin(d))
        g = gt[j]
        if d[j] > 12.0:
            continue
        sz = g["size"]
        pe = (1.5 * (b["pw"] * PX) ** 2 * (b["pL"] * PX)) ** (1 / 3)
        fe = (1.5 * max(b["width"], 1) ** 2 * b["len"]) ** (1 / 3)
        rows.append((seed, g["d"], sz["d"], sz["L"], b["pw"] * PX, b["pL"] * PX, pe, fe, b["width"], b["len"], b["asp_hat"], k_cal))
R = np.array(rows)
print("n matched needle blobs with profile:", len(R))
bins = [0, 15, 20, 25, 30, 35, 40, 45, 50, 60, 80, 200]
print("true eqd bin | n | prof_w/true_w | prof_L/true_L | prof_eqd/true_eqd (median, p10-p90) | foot_eqd/true | k*prof/true")
for lo, hi in zip(bins[:-1], bins[1:]):
    s = (R[:, 1] >= lo) & (R[:, 1] < hi)
    if s.sum() < 3:
        continue
    r = R[s]
    f = lambda a: "%.2f (%.2f-%.2f)" % (np.median(a), np.percentile(a, 10), np.percentile(a, 90))
    print("%3d-%3d  n=%3d  w %s  L %s  eqd %s  foot %s  kp %s" % (lo, hi, s.sum(), f(r[:, 4] / r[:, 2]), f(r[:, 5] / r[:, 3]), f(r[:, 6] / r[:, 1]),
                                                              f(r[:, 7] / r[:, 1]), f(r[:, 11] * r[:, 6] / r[:, 1])))
# truth size distribution of rods
for seed in [int(s) for s in sys.argv[1:]]:
    D = json.load(open(LAB + f"n1_{seed}.json"))
    x0, y0 = D["start"]
    gt = [g for g in D["gt"] if g["raw"].get("population") == "ZnO rod" and abs(g["x"] - x0) <= 3000 and abs(g["y"] - y0) <= 3000]
    ds = np.array([g["d"] for g in gt])
    print("seed", seed, "n rods in region", len(gt), "eqd hist", np.histogram(ds, bins=[0, 10, 20, 30, 35, 40, 45, 50, 60, 80, 120, 400])[0])
