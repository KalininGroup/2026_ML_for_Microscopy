"""Score shared/ctf_fit.py on cached self-cases: python shared/ctf_eval_mine.py [noise-free|all] [n_per_dose]"""
import collections, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ctf_fit as F
from ctf_selfscore import CACHE, case_score

which = sys.argv[1] if len(sys.argv) > 1 else "all"
nmax = int(sys.argv[2]) if len(sys.argv) > 2 else 99
by, cnt = collections.defaultdict(list), collections.Counter()
for t in json.load(open(os.path.join(CACHE, "truth_1.json"))):
    if which != "all" and t["dose"] != which or cnt[t["dose"]] >= nmax:
        continue
    cnt[t["dose"]] += 1
    p = F.fit(np.load(os.path.join(CACHE, t["file"])), t["pixel_A"])
    s = case_score(p, t); by[t["dose"]].append(s)
    print(t["file"], [round(p[k], 1) for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")], "truth",
          [round(t[k], 1) for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")], "ncc", round(p["score"], 2), "score", round(s, 1), flush=True)
res = {k: round(float(np.mean(v)), 1) for k, v in by.items()}; res["mean"] = round(float(np.mean([np.mean(v) for v in by.values()])), 1)
print(json.dumps(res))
