"""Host vs ours on each of the host's four beam/resist processes (SEM or STEM, PMMA/Si or HSQ/Si).

Pools the three unseen-layout portal sweeps, which all cover the four presets:
results/external_sweep.csv (8 families), path_eval.csv (8 families, other seeds) and
new_shapes_eval.csv (5 new families). Score: IoU after dwell-tick rounding (the portal's
virtual IoU). Ours = the nominal margin planner. 63 layouts per process.
"""
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent / 'results'
OURS = {'external_sweep.csv': 'Margin (ours)', 'path_eval.csv': 'Ours, nominal', 'new_shapes_eval.csv': 'Ours, nominal'}
d = defaultdict(dict)
for f, ours in OURS.items():
    for r in csv.DictReader(open(R / f)):
        who = {'Host v2 inverse': 'host', ours: 'ours'}.get(r['method'])
        if who:
            d[r['preset']][(f, r['family'], r['seed'], who)] = float(r['virtual_iou'])
print(f"{'process':14} {'n':>3} {'host':>6} {'ours':>6} {'ours min':>9} {'ours < host':>12}")
for p in ['SEM PMMA/Si', 'SEM HSQ/Si', 'STEM PMMA/Si', 'STEM HSQ/Si']:
    keys = sorted({k[:3] for k in d[p]})
    h = np.array([d[p][k + ('host',)] for k in keys]); o = np.array([d[p][k + ('ours',)] for k in keys])
    print(f'{p:14} {len(keys):3d} {h.mean():6.3f} {o.mean():6.3f} {o.min():9.3f} {int((o < h).sum()):12d}')
