"""Extra outcomes for the (idealised) hand rule: gain set to rho*Ki_crit for several rho (SIMULATED). usage: run_table2.py split seed0 n out.json"""
import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, cases
split, seed0, n, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
RHOS = [0.15, 0.25, 0.35, 0.5, 0.65, 0.8]
rows = []
for cause in cases.CAUSES:
    for i in range(n):
        seed = seed0 + i
        c = cases.draw_case(seed, split, cause); h, info = cases.build(c)
        o = {}
        for rho in RHOS:
            o["rho_%.2f" % rho] = cases.metrics(c, h, cases.run(c, h, {"Ki_abs": rho*info["Ki_crit"]}))
        rows.append(dict(seed=seed, cause=cause, outcomes=o))
    print(cause, flush=True)
json.dump(rows, open(out, "w"))
