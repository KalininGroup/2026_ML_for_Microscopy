import json
import numpy as np

path = "<repo>/results/factory_runs/1218-044718_find_particles_X16/loop1/find_particles/try0/runs.jsonl"
subsets = {"7pt": (-3, -2, -1, 0, 1, 2, 3), "5pt(-3,-1.. )": (-3, -2, 0, 2, 3), "4pt(-3,-1,1,3)": (-3, -1, 1, 3),
           "4pt(-2,-1,1,2)": (-2, -1, 1, 2), "3pt(-3,0,3)": (-3, 0, 3), "5pt(-3,-1,0,1,3)": (-3, -1, 0, 1, 3)}
rows = []
for l in open(path):
    d = json.loads(l)
    fc = d["returned"]["focus_contrast"]
    rows.append((d["seed"], dict((a, b) for a, b in fc), d["returned"]["focus_offset_um"]))
for name, sub in subsets.items():
    out = []
    for seed, fc, f7 in rows:
        o = np.array(sub, float); c2 = np.array([fc[float(s)] ** 2 for s in sub])
        cf = np.polyfit(o, c2, 2)
        f = -cf[1] / (2 * cf[0]) if cf[0] > 0 else float("nan")
        out.append(f - f7)
    print(name, "f0 - f0(7pt) per seed (um):", np.round(out, 2))
