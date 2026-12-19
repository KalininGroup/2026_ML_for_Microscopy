import numpy as np, sys
from evaluate import PRESETS, run, summary
from risk_planner import RiskPlanner
for name in ("trimer", "hexagon", "islands", "fenced_hexagon"):
    design, settings = PRESETS[name]
    seeds = np.random.default_rng(12345).integers(2**31, size=300)   # tuning seeds, separate from the evaluation seed
    line = []
    for F in (10, 20, 40, 80, 160):
        for w in (0.0, 0.3, 1.0):
            s = summary(run(RiskPlanner(F=F, w_a=w, blocking=False), design, settings, seeds, "fast"))
            line.append((F, w, s["exact"], round(s["exposure"], 2)))
    print(name, line, flush=True)
