"""Offline analysis of m1 rows against truth: what are the detections that pass the window?"""
import math, pickle, sys
import numpy as np
from scipy.spatial import cKDTree

ROOT = "results/factory_runs/1218-031134_find_particles_X10/"
LAB = ROOT + "lab/find_particles/"
seed = int(sys.argv[1])
R = pickle.load(open(LAB + "m1_rows_%d.pkl" % seed, "rb"))
rows, pix = R["rows"], R["pix"]
d = pickle.load(open(LAB + "l3_det%d.pkl" % seed, "rb"))
lo, hi, amin, amax = d["lo"], d["hi"], d["amin"], d["amax"]
T, E, A, want = d["T"], d["E"], d["A"], d["want"]
print("seed", seed, "lo hi", lo, hi, "asp", amin, amax, "n true", len(T), "wanted", int(want.sum()))
Tx = T  # positions in the same frame as o["pos"]?
tree = cKDTree(Tx)
P = np.array([o["pos"] for o in rows])
print("pos range", P.min(0), P.max(0), "truth range", Tx.min(0), Tx.max(0))
dist, idx = tree.query(P)
for o, dd, i in zip(rows, dist, idx):
    o["near"] = int(i)
    o["dist"] = float(dd)
    o["hit"] = dd <= 0.5 * E[i] + 5
    o["hit_w"] = bool(o["hit"] and want[i])
    L = o["major"] / 1.1547 * pix
    w = max(o["minor"] / 1.1547 * pix, 1e-6)
    o["L"], o["w"] = L, w
    o["asp"] = max(L / w, 1.0)
    if o["asp"] < 2.1:
        dA = math.sqrt(4 * o["area"] * pix * pix / math.pi)
        o["eqd"] = dA if dA < 25 else 1.2407 * math.sqrt(o["area"]) * pix
    else:
        o["eqd"] = (1.5 * w * w * L) ** (1 / 3)
elong = amax >= 2.1
lo_f, hi_f = (0.95, 1.3) if elong else (0.9, 1.15)
a_lo, a_hi = (0.7, 1.3) if elong else (0.85, 1.15)
sel = [o for o in rows if lo_f * lo <= o["eqd"] <= hi_f * hi and a_lo * amin <= o["asp"] <= a_hi * amax]
print("selected", len(sel), "hit wanted", sum(o["hit_w"] for o in sel), "hit unwanted", sum(o["hit"] and not o["hit_w"] for o in sel),
      "no particle", sum(not o["hit"] for o in sel))
used = set()
for o in sel:
    if o["hit_w"]:
        used.add(o["near"])
print("distinct wanted covered", len(used), "of", int(want.sum()))
# wanted particles never detected at all (any window)
anyhit = set(o["near"] for o in rows if o["hit_w"])
print("wanted with any detection (any window):", len(anyhit))
cat = {"wanted": [o for o in sel if o["hit_w"]], "unwanted-particle": [o for o in sel if o["hit"] and not o["hit_w"]],
       "none": [o for o in sel if not o["hit"]]}
for k, v in cat.items():
    if not v:
        continue
    print("==", k, len(v))
    for f in ("eqd", "asp", "L", "w", "area", "solidity", "meanI", "minI", "fill_ratio", "ext", "edge"):
        a = np.array([o[f] for o in v])
        print("  %-10s pct 10/25/50/75/90: %s" % (f, np.percentile(a, [10, 25, 50, 75, 90]).round(2)))
# true info for the unwanted-particle hits
v = cat["unwanted-particle"]
if v:
    print("true eqd of unwanted hits", np.percentile([E[o["near"]] for o in v], [10, 25, 50, 75, 90]).round(1),
          "true asp", np.percentile([A[o["near"]] for o in v], [10, 25, 50, 75, 90]).round(1))
# wanted truth: sizes
Wi = np.where(want)[0]
print("wanted true eqd pct", np.percentile(E[Wi], [10, 50, 90]).round(1), "asp", np.percentile(A[Wi], [10, 50, 90]).round(1))
# for wanted-hit: measured/true
v = cat["wanted"]
print("measured eqd / true eqd", np.percentile([o["eqd"] / E[o["near"]] for o in v], [10, 25, 50, 75, 90]).round(2))
print("measured asp / true asp", np.percentile([o["asp"] / A[o["near"]] for o in v], [10, 25, 50, 75, 90]).round(2))
# duplicates: how many selected hits per wanted particle
from collections import Counter
cnt = Counter(o["near"] for o in cat["wanted"])
print("hits per wanted particle:", Counter(cnt.values()))
