#!/bin/bash
# Train a variant (wider LoRA, plain small model, or distillation) and run no-retrieval inference.
# usage: sbatch -J t28_<tag> job_variant.sh <tag> <train script> [train args...]
#   e.g. job_variant.sh qwen3vl8b_wide train_vlm.py --base unsloth/Qwen3-VL-8B-Instruct --wide --r 16 --alpha 16
#        job_variant.sh qwen3vl2b_kd   train_kd.py  --student unsloth/Qwen3-VL-2B-Instruct --teacher ckpt_qwen3vl8b/final
#SBATCH -A nua10_cr_default
#SBATCH -p standard
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH -o /scratch/ypz5502/hackathon_2.8/ft/logs/%x_%j.log
set -e
TAG=$1; SCRIPT=$2; shift 2
cd /scratch/ypz5502/hackathon_2.8/ft
export HF_HOME=/scratch/ypz5502/hf_cache HF_HUB_DISABLE_PROGRESS_BARS=1
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "variant $TAG: $SCRIPT $*"
venv_ft/bin/python $SCRIPT "$@" --out smoke_$TAG --max_steps 2
venv_ft/bin/python infer_vlm.py --adapter smoke_$TAG/final --k 0 --n 2 --bs 2 --out smoke_${TAG}_k0.jsonl
echo SMOKE_OK
venv_ft/bin/python $SCRIPT "$@" --out ckpt_$TAG
venv_ft/bin/python infer_vlm.py --adapter ckpt_$TAG/final --k 0 --out ft_${TAG}_k0.jsonl
echo "DONE $TAG"
