"""B: sensitivity of multi-branch reset detection to its thresholds on real maps (log B-15).

    python scripts/b_real_branch_sweep.py

For each (peak prominence, minimum branch length in nu) setting, runs the method="branches"
reset detector on the prepared real panels and prints how many resets it finds and where.
There is no ground truth for real maps; this measures stability, not correctness.
"""
import numpy as np
import cascade_hunters as ch
import ch_team.features as F
from cascade_hunters.io import gate_to_nu

PANELS = [("wong2020", "fig1c_low_res"), ("oh2021", "fig1c"), ("choi2021natphys", "fig4a")]
SETTINGS = [(0.1, 0.15), (0.2, 0.3), (0.3, 0.3), (0.3, 0.5)]

maps = []
for ds, p in PANELS:
    x = ch.load_experiment(ds, p)
    maps.append((ds, *F.prepare_real(x["didv"], x["bias"], gate_to_nu(x["gate"], x["panel_meta"]))))
orig = F._peaks
for prom, minlen in SETTINGS:
    F._peaks = lambda c, rel_height=0.15, prominence=prom: orig(c, rel_height=max(rel_height, prom), prominence=prominence)
    print(f"prominence {prom}, min branch length {minlen} nu:")
    for ds, d, b, nu in maps:
        r = F._resets_from_branches(d, b, nu, min_len_nu=minlen)
        print(f"   {ds:16s} {len(r):2d}  {[round(float(z['nu']), 1) for z in r]}")
F._peaks = orig
