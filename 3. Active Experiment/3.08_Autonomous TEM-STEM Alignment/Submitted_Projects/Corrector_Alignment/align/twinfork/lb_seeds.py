# The submitted entry on the stock twin (vendor/TEM-view at the pinned commit, kit patches only), on seeds beyond the
# leaderboard's, scored offline with the twin's own score(): is 96.7 typical? Usage: lb_seeds.py a-b
import sys, os
sys.path.insert(0, "vendor/TEM-view-hackathon-2026/kit"); sys.path.insert(0, "align")
os.environ["TEMVIEW_ROOT"] = "vendor/TEM-view"
import temview_kit as tk, submission as SUB

a, b = map(int, sys.argv[1].split("-"))
m = tk.connect()
for s in range(a, b + 1):
    m.set(kV=200); info = m.challenge("corrector-ronch", seed=s)
    budget = info.get("budget", 150)
    SUB.align(tk.Sealed(m, budget=budget), {"id": "corrector-ronch", "budget": budget})
    r = m.score(); m.end_challenge()
    print(f"lb seed {s}: score {r['score']:3d} success {r['success']}", flush=True)
