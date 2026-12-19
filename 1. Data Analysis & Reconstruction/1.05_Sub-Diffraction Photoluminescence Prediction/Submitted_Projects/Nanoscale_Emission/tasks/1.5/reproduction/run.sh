#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
: "${PLB_DATA15:?Set PLB_DATA15 to the directory holding all 15 files}"
export PLB_OUT="$PWD/out"
mkdir out
for stage in run/src/0*.py; do python3 -I "$stage"; done
python3 -c 'import json; d=json.load(open("out/evaluation.json"))["scores"]["pooled"]; print({k:d[k]["all"] for k in ("baseline_fixed", "height_auto", "auto")})'
