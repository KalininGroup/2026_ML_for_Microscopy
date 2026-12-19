#!/usr/bin/env bash
# Compare assignment methods. Score against the reference after freezing every model.
set -euo pipefail
umask 077
export INTEGRATION="$(realpath "$1")"
reference=$(realpath "$2")
out=$(realpath -m "$3")
test -s "$INTEGRATION/integ.pkl"
test -s "$INTEGRATION/export/frames.csv"
test -s "$reference"
export NPROC="${NPROC:-2}" AMBIGATOR="${AMBIGATOR:-ambigator}"
command -v "$AMBIGATOR" >/dev/null
mkdir "$out"
cd "$(dirname "$0")"
export PYTHONPATH="$PWD" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
for stage in prepare compare solves; do
    "${PYTHON:-python3}" "comparison/$stage.py" "$out"
done
"${PYTHON:-python3}" comparison/score.py "$out" "$reference"
"${PYTHON:-python3}" comparison/diagnostics.py "$out"
