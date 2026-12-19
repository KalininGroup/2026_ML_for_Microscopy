#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python3 - <<'PY'
import hashlib,json
from pathlib import Path
for name,expected in json.load(open('split.json'))['sha256'].items():
    if hashlib.sha256((Path('inputs/training')/name).read_bytes()).hexdigest()!=expected:
        raise SystemExit('Wrong training input '+name)
PY
mkdir checkpoints
for branch in B0 continuation dice; do python3 model_cuda.py "$branch"; done
