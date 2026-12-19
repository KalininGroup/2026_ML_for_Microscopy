import json, sys, numpy as np; from pathlib import Path; from collections import defaultdict
a, b = defaultdict(list), defaultdict(list)
for f in Path(sys.argv[1]).glob("*.json"):
    r = json.loads(f.read_text()); a[r["sample"]].append(r.get("score", 0)); b[r["sample"]].append(r.get("perfect", 0))
for s in sorted(a): print("%-24s mine %+.3f  perfect %.3f" % (s, np.mean(a[s]), np.mean(b[s])))
print("%-24s mine %+.3f  perfect %.3f" % ("ALL", np.mean([max(0, np.mean(v)) for v in a.values()]), np.mean([np.mean(v) for v in b.values()])))
