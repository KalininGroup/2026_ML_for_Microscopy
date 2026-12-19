#!/usr/bin/env bash
# Which Ronchigrams does the estimator need?
# Trains one model per subset of the defocus offsets of data set v1_bin2
# (index: 0 -> 0 nm, 1 -> -20, 2 -> +20, 3 -> -60, 4 -> +60) and runs the closed loop on the
# development seeds for each. About 7 minutes per subset on an RTX 3060.
#   bash scripts/frame_ablation.sh <data folder> [python bin dir]
set -euo pipefail
DATA=$1
BIN=${2:-.venv/bin}
for frames in 0 1,2 0,2 0,1,2 0,3,4; do
  name=v1_bin2_f${frames//,/}
  [ -f runs/$name/result.json ] || "$BIN"/temalign train "$DATA" runs/$name --epochs 40 --val-shards 8 --frames $frames > runs/$name.log 2>&1
  "$BIN"/temalign closedloop runs/$name/model.pt --seeds 1-10 --device cuda --out outputs/eval/closedloop_${name}_dev.json > outputs/eval/closedloop_${name}_dev.log 2>&1
  echo "$name done: $(grep score_mean outputs/eval/closedloop_${name}_dev.log) $(grep used_mean outputs/eval/closedloop_${name}_dev.log)"
done
