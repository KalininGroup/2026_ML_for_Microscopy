#!/usr/bin/env bash
# First experiment: generate data set v1, then train the first estimator.
# Run from the repo root, detached:
#   nohup bash scripts/run_v1.sh > outputs/run_v1.log 2>&1 &
# Data generation is CPU only (64 simulators). Training takes the first idle GPU (below 1 GB used)
# and stops if none is idle.
set -euo pipefail
DATA=outputs/data/v1
RUN=runs/v1
mkdir -p outputs runs

# 160 shards x 250 samples = 40,000 samples on challenge seeds 100000-139999 (about 26 GB).
.venv/bin/temalign datagen "$DATA" --shards 160 --samples 250 --workers 64 --seed-start 100000

GPU=""
for i in 1 2 3; do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$i")
  if [ "$used" -lt 1000 ]; then GPU=$i; break; fi
done
if [ -z "$GPU" ]; then echo "no idle GPU among 1-3: training not started"; exit 1; fi
echo "training on GPU $GPU"

# The last 8 shards (2,000 samples, seeds 138000-139999) are the validation set.
CUDA_VISIBLE_DEVICES=$GPU .venv/bin/temalign train "$DATA" "$RUN" --epochs 40 --val-shards 8
