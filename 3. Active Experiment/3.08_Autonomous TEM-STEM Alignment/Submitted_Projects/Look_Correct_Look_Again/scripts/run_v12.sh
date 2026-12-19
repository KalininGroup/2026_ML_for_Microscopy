#!/usr/bin/env bash
# Does four times the data lower the one-step error?
# Bins data set v2, links v1_bin2 + v2_bin2 into one folder and trains on it. The v2 links are
# named shard_-NNNN so that they sort first and the validation shards stay the last 8 of v1,
# the same 2,000 samples as for the models trained on v1 alone. Run from the repo root, detached:
#   nohup bash scripts/run_v12.sh <gpu index> > outputs/run_v12.log 2>&1 &
set -euo pipefail
GPU=$1
D=outputs/data
[ "$(ls $D/v2/shard_*.npz | wc -l)" -eq 480 ] || { echo "v2 is not complete"; exit 1; }
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
[ "$used" -lt 1000 ] || { echo "GPU $GPU is in use"; exit 1; }
.venv/bin/temalign bin-data $D/v2 $D/v2_bin2 --workers 32
mkdir -p $D/v12_bin2
for f in $D/v1_bin2/shard_*.npz; do ln -sf "$(realpath "$f")" $D/v12_bin2/; done
for f in $D/v2_bin2/shard_*.npz; do n=$(basename "$f"); ln -sf "$(realpath "$f")" "$D/v12_bin2/shard_-${n#shard_}"; done
CUDA_VISIBLE_DEVICES=$GPU .venv/bin/temalign train $D/v12_bin2 runs/v12_bin2 --epochs 40 --val-shards 8
