#!/usr/bin/env bash
# Reproduce the Task 2.8 result: Qwen3-VL-8B, wide QLoRA (r=16, alpha=16, vision + attention + MLP).
# Trains on the 3,155-image train split only; predicts the 352 test images; scores them with the
# JARVIS-Leaderboard metric (StructureMatcher stol=0.5, angle_tol=10, ltol=0.3).
#   bash run.sh            # rebuild the shipped adapter, predict, score
#   TRAIN=1 bash run.sh    # retrain the adapter first (about 4 h on one A100)
set -euo pipefail
cd "$(dirname "$0")"
OUT=${OUT:-out}; mkdir -p "$OUT"
export HF_HOME=${HF_HOME:-$PWD/.hf_cache} HF_HUB_DISABLE_PROGRESS_BARS=1

if [ "${TRAIN:-0}" = "1" ]; then
  ADAPTER="$OUT/ckpt_qwen3vl8b_wide/final"
  (cd ft && python train_vlm.py --base unsloth/Qwen3-VL-8B-Instruct --wide --r 16 --alpha 16 \
      --out "../$OUT/ckpt_qwen3vl8b_wide")
else
  ( cd adapter_qwen3vl8b_wide
    [ -f adapter_model.safetensors ] || cat adapter_model.safetensors.part* > adapter_model.safetensors
    sha256sum -c adapter_model.sha256 )
  ADAPTER="adapter_qwen3vl8b_wide"
fi

(cd ft && python infer_vlm.py --adapter "../$ADAPTER" --k 0 --out "../$OUT/preds_qwen3vl8b_wide.jsonl")
(cd fewshot && python lb_metrics.py "qwen3vl8b_wide=../$OUT/preds_qwen3vl8b_wide.jsonl")
echo "Predictions: $OUT/preds_qwen3vl8b_wide.jsonl"
