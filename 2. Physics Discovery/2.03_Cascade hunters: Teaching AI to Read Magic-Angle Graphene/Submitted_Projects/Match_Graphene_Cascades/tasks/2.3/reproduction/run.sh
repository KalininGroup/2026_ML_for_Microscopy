#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ $# -gt 1 || ( ${1:-dev} != dev && ${1:-dev} != test ) ]]; then
    echo "Usage: bash run.sh [dev|test]" >&2
    exit 2
fi
: "${CASCADE_SOURCE:?Set CASCADE_SOURCE to the challenge checkout}"
test "$(git -C "$CASCADE_SOURCE" rev-parse HEAD)" = 8939a6f1ddae4e637b2b1c8d1a9452294f72674d
export CASCADE_HUNTERS_DATA="$PWD/data" PYTHONPATH="$CASCADE_SOURCE/src"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ ${1:-dev} == test ]]; then
    mkdir -p results
    python3 code/predict.py full data/pseudo/test results/test_full.json
    python3 code/pack.py results/test_full.json results/blind-predictions.csv
    python3 - <<'PY'
import csv
import hashlib
from pathlib import Path

path = Path("results/blind-predictions.csv")
with path.open(newline="") as stream:
    ids = [row["id"] for row in csv.DictReader(stream)]
if len(ids) != 240 or len(set(ids)) != 240:
    raise SystemExit("Expected 240 distinct test predictions")
digest = hashlib.sha256(path.read_bytes()).hexdigest()
print(f"{path} · {len(ids)} cases · SHA-256 {digest}")
if digest != "90970d729152dfb01bc803de9bd05544461922aa076a6ba29f39d42377369826":
    raise SystemExit("CSV differs from the submission. Check the dataset revision and numerical environment.")
print("Exact match to the submitted CSV, including all three uncertainty columns.")
PY
    exit 0
fi
test -s data/pseudo/dev/answers.csv
mkdir -p results
for arm in starter fixed full; do
    python3 code/predict.py "$arm" data/pseudo/dev "results/dev_$arm.json"
    if [[ $arm = full ]]; then
        python3 code/pack.py results/dev_full.json results/dev_uncertainty.csv
    fi
    python3 code/verify.py "$arm"
done
