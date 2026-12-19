"""The fair zero of the score: answer the middle of every allowed range, without looking at any recording. python midpoint.py -> results/midpoint.json
Same 24 instruments as `python twin.py check 24 WORKERS 9000`, same scorer."""
import json, os, sys
import numpy as np
C = "../../ext/TEM-view-hackathon-2026/challenges/01-twin-vs-reality"; sys.path.insert(0, C)
from score_profile import score
LIM = {k: v["allowed"] for k, v in json.load(open(C + "/data/mystery-A/README.json"))["fit_these"].items()}
middle = {k: (a + b) / 2 for k, (a, b) in LIM.items()}; R = []
for i in range(24):
    rng = np.random.default_rng(9000 + i); truth = {k: float(rng.uniform(*v)) for k, v in LIM.items()}; R.append(score(middle, truth))
out = dict(answer=middle, mean=round(float(np.mean([r["total"] for r in R])), 2), worst=min(r["total"] for r in R), best=max(r["total"] for r in R),
           per_parameter={k: round(float(np.mean([r["per_parameter"][k] for r in R])), 1) for k in LIM})
os.makedirs("results", exist_ok=True); json.dump(out, open("results/midpoint.json", "w"), indent=1); print(json.dumps(out, indent=1))
