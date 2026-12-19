#!/usr/bin/env bash
# Frozen-method run on the full 500-scene ladder test split (404 scenes).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=repos/DL4EM_michack3-trustworthy-atoms/.venv/Scripts/python
D=repos/DL4EM_michack3-trustworthy-atoms/data/prepared/ladder-500
OUT=trust_layer/out/ladder500-test

(cd repos/DL4EM_michack3-trustworthy-atoms && ./.venv/Scripts/python -m atoms_challenge.cli baseline \
  --data data/prepared/ladder-500 --split test --out outputs/ladder500-test > /dev/null)
echo "starter baseline done"
$PY trust_layer/extract.py --data "$D" --split test --out "$OUT"
$PY trust_layer/make_predictions.py --features "$OUT" --out "$OUT/predictions.csv"
for m in raw gaussian raw_zfilter; do
  $PY -m atoms_challenge.cli evaluate --data "$D" --split test \
    --predictions "$OUT/predictions.csv" --method "$m" --out "$OUT/eval-$m" > /dev/null
done
echo "all done"
