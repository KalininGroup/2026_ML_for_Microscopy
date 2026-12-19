# exp47: is the TEM task's leftover (97.0 on seeds 1-10; a +0.2 to +1 nm overfocus bias seen earlier) the same
# fixed-specimen effect as the corrector's (exp45)? Held-out seeds 101-120, our submission through tk.Sealed as in
# evaluate.py; prints the twin's score breakdown per seed so a constant offset would show.
import sys, json
sys.path.insert(0, "vendor/TEM-view-hackathon-2026/kit"); sys.path.insert(0, "align")
import numpy as np, temview_kit as tk, submission as SUB

m = tk.connect(); rows = []
for s in range(101, 121):
    m.set(kV=200); info = m.challenge("tem-focus-stig", seed=s)
    task = {"id": "tem-focus-stig", "target": info["target"], "task": info["task"], "budget": 60}
    SUB.align(tk.Sealed(m, budget=60), task)
    r = m.score(); m.end_challenge(); rows.append(r)
    if s == 101: print(json.dumps(r, default=str)[:500], flush=True)
    print(s, {k: v for k, v in r.items() if k not in ("verdict",)}, flush=True)
print("mean", np.mean([r["score"] for r in rows]))
