#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir provenance results
python3 src/native.py
python3 src/registration.py
python3 src/analyze.py 1 2
python3 src/zoom_fit.py
python3 - <<'PY'
import csv
from collections import defaultdict
groups = defaultdict(list)
for i in range(1,5):
    with open(f"results/set{i}-{'tracks' if i < 3 else 'broad'}.csv") as f:
        for r in csv.DictReader(f):
            groups[i,r['first_scan'],r['local_site']].append(r['accepted'])
if len(groups)!=246 or any(len(v)!=2 for v in groups.values()):
    raise SystemExit('Incomplete pairs')
n = sum(v==['1','1'] for v in groups.values())
print(n, 'of', len(groups), 'supported')
if n!=107:
    raise SystemExit('Unexpected count')
PY
