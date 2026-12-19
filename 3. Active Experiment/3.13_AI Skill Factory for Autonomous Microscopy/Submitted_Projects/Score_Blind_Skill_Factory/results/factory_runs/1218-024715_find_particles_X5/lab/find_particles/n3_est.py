"""n3: candidate size estimators for needles vs truth (development only)."""
import json, math, sys
import numpy as np

LAB = "results/factory_runs/1218-024715_find_particles_X5/lab/find_particles/"
PX = 2.93603396
R = []
for seed in [401, 210, 178]:
    D = json.load(open(LAB + f"n1_{seed}.json"))
    gt = [g for g in D["gt"] if g["raw"].get("population") == "ZnO rod"]
    gx = np.array([g["x"] for g in gt]); gy = np.array([g["y"] for g in gt])
    for b in D["blobs"]:
        if b.get("pw") is None or not b["needle"] or not b["edge_ok"] or b["in_zone"]:
            continue
        d = np.hypot(gx - b["x"], gy - b["y"]); j = int(np.argmin(d)); g = gt[j]
        if d[j] > 12.0:
            continue
        R.append(dict(seed=seed, true=g["d"], tw=g["size"]["d"], tL=g["size"]["L"], pw=b["pw"] * PX, pL=b["pL"] * PX,
                      fw=b["width"], fL=b["len"], ah=b["asp_hat"], k=D["out"]["profile_scale_vs_footprint"]))
print(len(R))
def eqd(w, L): return (1.5 * w * w * L) ** (1 / 3)
tr = np.array([r["true"] for r in R])
def rep(name, est):
    est = np.array(est); q = est / tr
    out = [name.ljust(34)]
    for lo, hi in [(15, 25), (25, 35), (35, 40), (40, 50)]:
        s = (tr >= lo) & (tr < hi)
        out.append("%d-%d: %.2f [%.2f-%.2f]" % (lo, hi, np.median(q[s]), np.percentile(q[s], 10), np.percentile(q[s], 90)))
    print("  ".join(out))
rep("A k_cal*prof_eqd", [r["k"] * eqd(r["pw"], r["pL"]) for r in R])
rep("B prof w+2.5, L+2.5", [eqd(r["pw"] + 2.5, r["pL"] + 2.5) for r in R])
rep("B2 prof w+2.9(1px), L+2.9", [eqd(r["pw"] + PX, r["pL"] + PX) for r in R])
rep("B3 w+2.9, L from a_hat*w", [eqd(r["pw"] + PX, max(r["ah"], 3.0) * (r["pw"] + PX)) for r in R])
rep("B4 w+2.9, L=max(pL+2.9, 3w)", [eqd(r["pw"] + PX, max(r["pL"] + PX, 3 * (r["pw"] + PX))) for r in R])
rep("C prof_w only *1.957 (+2.5)", [1.957 * (r["pw"] + 2.5) for r in R])
rep("D footprint eqd", [eqd(max(r["fw"], 1), r["fL"]) for r in R])
rep("E k*prof_w -> eqd with pL", [eqd(r["k"] * r["pw"], r["k"] * r["pL"]) for r in R])
# footprint width vs true width
for lo, hi in [(15, 25), (25, 35), (35, 40), (40, 50)]:
    s = [(r["fw"], r["pw"], r["tw"]) for r in R if lo <= r["true"] < hi]
    s = np.array(s)
    print("true eqd %d-%d: n=%d true_w %.1f  prof_w %.1f  foot_w %.1f  (diff prof %.2f  foot %.2f)" % (lo, hi, len(s), np.median(s[:, 2]), np.median(s[:, 1]), np.median(s[:, 0]),
          np.median(s[:, 2] - s[:, 1]), np.median(s[:, 2] - s[:, 0])))
# classification at the cut 40 for A and B2: counts among matched blobs
for name, f in [("A", lambda r: r["k"] * eqd(r["pw"], r["pL"])), ("B2", lambda r: eqd(r["pw"] + PX, r["pL"] + PX)),
                ("B4", lambda r: eqd(r["pw"] + PX, max(r["pL"] + PX, 3 * (r["pw"] + PX))))]:
    for seed in [401]:
        e = np.array([f(r) for r in R if r["seed"] == seed]); t = np.array([r["true"] for r in R if r["seed"] == seed])
        sel = e >= 40
        print(name, "seed", seed, "est>=40:", int(sel.sum()), "of which true>=40:", int((sel & (t >= 40)).sum()), " true>=40 total with profile:", int((t >= 40).sum()))
