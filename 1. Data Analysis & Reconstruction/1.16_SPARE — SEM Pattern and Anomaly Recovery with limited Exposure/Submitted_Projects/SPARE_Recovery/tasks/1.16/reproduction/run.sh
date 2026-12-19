#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir sample
for slot in 1 3; do
    python3 make_example.py "sample/$slot" --slots "$slot"
    python3 ../baseline/spare_pattern1_v1.py --inputs "sample/$slot/inputs.json" --output "sample/$slot.zip"
done
python3 - <<'PY'
import json
from zipfile import ZipFile
for slot in (1, 3):
    with ZipFile(f'sample/{slot}.zip') as z:
        result = json.loads(z.read('submission.json'))
        if result['defects']['synthetic-stripes'] != [[120, 76]]:
            raise SystemExit('Synthetic center mismatch')
print('Both slots recovered [120, 76]')
PY
