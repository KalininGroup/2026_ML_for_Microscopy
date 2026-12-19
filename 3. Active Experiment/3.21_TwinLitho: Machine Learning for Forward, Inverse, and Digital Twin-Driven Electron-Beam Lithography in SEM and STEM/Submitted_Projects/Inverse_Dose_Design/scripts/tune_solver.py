"""Tune the margin solver on our validation layouts only (seeds 50-61).

Never touches the host's held-out, bowtie or shifted-process scores.
Writes results/tuning.csv and prints the chosen setting.
"""
import itertools, csv, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tli import geometry, metrics, margin_inverse
from tli.bench import VALIDATION_CASES, SIZE, twins

nominal, _ = twins()
masks = [geometry(f, s, SIZE, nominal.process.pitch) for f, s in VALIDATION_CASES]
grid = dict(k=[6.0, 12.0, 24.0], margin=[0.05, 0.1, 0.15, 0.25], lam=[0.0, 1e-3, 1e-2])
rows = []
for k, margin, lam in itertools.product(*grid.values()):
    ious = []
    for t in masks:
        d, _ = margin_inverse(nominal, t, k=k, margin=margin, lam=lam)
        ious.append(metrics(nominal.forward(d) >= 1, t, 0.5)['IoU'])
    rows.append(dict(k=k, margin=margin, lam=lam, IoU=float(np.mean(ious))))
    print(rows[-1], flush=True)
out = Path(__file__).resolve().parent.parent / 'results' / 'tuning.csv'
with open(out, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
best = max(rows, key=lambda r: r['IoU'])
print('BEST', best)
