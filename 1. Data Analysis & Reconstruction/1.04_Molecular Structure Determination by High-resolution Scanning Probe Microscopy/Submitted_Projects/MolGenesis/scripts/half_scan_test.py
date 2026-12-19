"""Cryo-EM transplant ("half maps"): rank each experimental field from two disjoint halves of its scans; do they agree?
physics.npz = per-scan scores of the team's Physics stage (frames, 192 candidates, 36 angles). python -P halves.py <ResolveFusion> <out>"""
import json, sys, numpy as np
from itertools import combinations
from pathlib import Path
rf, out = Path(sys.argv[1]), Path(sys.argv[2])
cat = json.loads((rf/"catalog.json").read_text()); z = np.load(rf/"physics.npz"); rng = np.random.default_rng(1)
core = [c["core"] for c in cat]; grp = [c["group"].split("_")[0] for c in cat]
res = []
for f in z.files:
    a = z[f]; n = len(a)
    if a.ndim != 3 or n < 4: res.append(dict(field=f, scans=n, note="under 4 scans, not split")); continue
    agree = np.zeros(3); T = 500
    for _ in range(T):
        p = rng.permutation(n); A, B = p[:n//2], p[n//2:2*(n//2)]
        i, j = (int(a[h].mean(0).max(1).argmax()) for h in (A, B))
        agree += [i == j, core[i] == core[j], grp[i] == grp[j]]
    full = int(a.mean(0).max(1).argmax())
    res.append(dict(field=f, scans=n, full_top=cat[full]["id"], same_molecule_pct=round(100*agree[0]/T), same_core_pct=round(100*agree[1]/T), same_group_pct=round(100*agree[2]/T)))
(out/"halves.json").write_text(json.dumps(res, indent=1))
for r in res: print(r)

# height-balanced split: odd-numbered vs even-numbered scans
oe = []
for f in z.files:
    a = z[f]
    if len(a) < 4: continue
    i, j = (int(a[s::2].mean(0).max(1).argmax()) for s in (0, 1))
    oe.append(dict(field=f, odd=cat[i]["id"], even=cat[j]["id"], same_molecule=i == j, same_core=core[i] == core[j], same_group=grp[i] == grp[j]))
(out/"halves_odd_even.json").write_text(json.dumps(oe, indent=1))
u = [r for r in oe if r["field"] not in ("H2Pc", "repeat")]
print("unknown fields", len(u), {k: sum(r[k] for r in u) for k in ("same_molecule", "same_core", "same_group")})
