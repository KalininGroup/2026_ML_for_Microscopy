"""Build the cone template bank (npz) from the sweep frames of scripts/ml_sweep.py (tag 'bank')."""
import sys, glob, json, math
import numpy as np
sys.path.insert(0, "src")
from semhunt.solvers import _metalens as ml
D = "scratch/ml/sweep/" + (sys.argv[1] if len(sys.argv) > 1 else "bank")
dirs = D.split(",") if "," in D else [D]
dirs = [dirs[0]] + ["scratch/ml/sweep/" + x for x in dirs[1:]]
out = sys.argv[2] if len(sys.argv) > 2 else "src/semhunt/solvers/data/cone_bank.npz"
DIAG = len(sys.argv) > 3 and sys.argv[3] == "diag"     # bank of the diagonal sectors only
rows = {}
for fn in sorted(sum([glob.glob(x + "/*.npz") for x in dirs], [])):
    d = np.load(fn); tp = json.loads(str(d["truth"]))
    rad = round(tp["pillar_diameter"] * 1e6 / 2, 5); cone = round(math.degrees(tp["cone_angle"]), 3)
    pr = ml.pillar_profile(list(d["imgs"]), float(d["metas"][0][2]), diag=DIAG)
    prev = rows.setdefault(rad, {}).get(cone)
    if prev is None:
        rows[rad][cone] = (pr["r"], pr["p"], pr["n"])
    else:   # another seed of the same template: count-weighted mean on the common bins
        r0, p0, n0 = prev
        k = min(len(r0), len(pr["r"]))
        rows[rad][cone] = (r0[:k], (p0[:k] * n0[:k] + pr["p"][:k] * pr["n"][:k]) / (n0[:k] + pr["n"][:k]), n0[:k] + pr["n"][:k])
rads = np.array(sorted(rows))
cones = np.array(sorted(set.intersection(*[set(v) for v in rows.values()])))
nb = int(max(max(v[0].max() for v in rows[r].values()) for r in rads)) + 1
r = np.arange(nb) + 0.5
T = np.full((len(rads), len(cones), nb), np.nan, np.float32)
rmax = np.zeros(len(rads))
for i, rd in enumerate(rads):
    for j, c in enumerate(cones):
        rr, pp, _ = rows[rd][c]
        k = np.round(rr - 0.5).astype(int)
        T[i, j, k] = pp
    rmax[i] = min(rows[rd][c][0].max() for c in cones)
import os; os.makedirs(os.path.dirname(out), exist_ok=True)
np.savez_compressed(out, rads=rads, cones=cones, r=r, T=T, rmax=rmax)
print("bank", T.shape, "rads", rads, "cones", cones, "missing", [(rd, sorted(set(rows[rd]) ^ set(cones))) for rd in rads if set(rows[rd]) != set(cones)])
