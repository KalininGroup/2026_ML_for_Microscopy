"""Class statistics of the collected GUI screens: python stats.py data"""
import json, sys, collections; from pathlib import Path
C, T, L = {}, collections.Counter(), collections.defaultdict(collections.Counter); n = 0; J = sorted(Path(sys.argv[1]).glob("*.json")); tot = 0; lay = collections.defaultdict(set)
for p in J:
    d = json.loads(p.read_text()); k = "SEM" if d["gui"] == "sem" else "TEM"; n += 1
    for e in d["elements"]: T[k, e["type"]] += 1; tot += 1
    for e in d["ids"]: C.setdefault(k, collections.Counter())[e["id"]] += 1; L[k, e["id"]][e["text"][:22]] += 1; lay[k, e["id"]].add(d["seed"])
print(n, "screens", tot / max(n, 1), "elements each"); print(T.most_common())
for k in C:
    print("\n==", k, len(C[k]))
    for i, c in C[k].most_common(): print(i, c, len(lay[k, i]), [t for t, _ in L[k, i].most_common(5)])
