#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
test "$(git -C rfi rev-parse HEAD)" = 07daee431579a27525445f765c48aade109fe9da
mkdir data
python3 - <<'PY'
import json, hashlib
for a in json.load(open('archives.json'))['archives']:
    key, expected = a['checksum'].split(':')
    with open(a['path'],'rb') as f:
        if hashlib.file_digest(f,key).hexdigest()!=expected:
            raise SystemExit('Wrong input '+a['name'])
PY
python3 scripts/prepare.py
python3 scripts/native.py --jobs 1
python3 scripts/mapfit.py
python3 scripts/polish.py all --jobs 1
python3 scripts/controls.py --jobs 1
python3 - <<'PY'
import json
from pathlib import Path
results=[json.loads(p.read_text()) for p in Path("results/equal_budget").glob("*.json")]
wins=sum(r['ssim_delta']>0 and r['abs_difference_delta']<0 for r in results)
print(wins, 'of', len(results))
if (wins,len(results))!=(17,50):
    raise SystemExit('Unexpected comparison')
PY
