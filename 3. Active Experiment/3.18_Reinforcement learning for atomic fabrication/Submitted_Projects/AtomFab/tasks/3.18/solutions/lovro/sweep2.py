import numpy as np, sys, time
from evaluate import PRESETS, run, summary
from risk_planner import RiskPlanner
from atomfab_gym.agents.reference import baseline
names = sys.argv[1].split(","); n = int(sys.argv[2])
for name in names:
    design, settings = PRESETS[name]
    seeds = np.random.default_rng(12345).integers(2**31, size=n)
    for label, pol in [("depth1", RiskPlanner(depth=1)), ("depth2", RiskPlanner(depth=2)), ("planner", baseline("planner"))]:
        t = time.time(); s = summary(run(pol, design, settings, seeds, "fast"))
        print(name, label, s["exact"], "/", n, "dmg", s["damage"], "exp %.2f act %.2f  %.0fs" % (s["exposure"], s["actions"], time.time() - t), flush=True)
