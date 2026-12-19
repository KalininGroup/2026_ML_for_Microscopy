#!/usr/bin/env bash
set -euo pipefail
stage=${1:?stage}
for field in 0 3; do
    python -u robust/combine.py --root shifts --pred shiftpred --out estimates --stage "$stage" --fov "$field"
done
python -u robust/evaluate.py --root shifts --estimate estimates --out aggregate_shifts --stage "$stage"
