# exp44: where the leaderboard corrector (90.9 on seeds 1-10, 60 of 150 acquisitions) loses its points.
# Held-out seeds 101-120 only; score() runs after each episode, never inside it. Prints the twin's score dict.
# usage: python align/exp44_budget.py BUDGETS     e.g. 60,148
import sys, json
sys.path.insert(0, "vendor/TEM-view-hackathon-2026/kit"); sys.path.insert(0, "align")
import numpy as np, temview_kit as tk, submission as SUB

# optional DS=start,stop,step (nm): the fine stage defocus set, 2 images per value
import os
if os.environ.get("DS"): SUB.DS = range(*map(int, os.environ["DS"].split(",")))
tem = tk.connect()
for budget in [int(b) for b in sys.argv[1].split(",")]:
    sc = []
    for seed in range(101, 121):
        tem.set(kV=200); tem.challenge("corrector-ronch", seed=seed)
        SUB.corrector(tem, budget)
        r = tem.score(); tem.end_challenge(); sc.append(r["score"])
        if seed == 101: print(json.dumps(r, default=str)[:600], flush=True)
    print(f"DS {list(SUB.DS)} budget {budget}: mean {np.mean(sc):.1f}, scores >= 90: {sum(s >= 90 for s in sc)}/20  scores {sc}", flush=True)
