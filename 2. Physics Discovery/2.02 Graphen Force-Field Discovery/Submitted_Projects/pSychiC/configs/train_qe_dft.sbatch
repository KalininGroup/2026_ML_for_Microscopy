#!/bin/bash
#SBATCH -A open
#SBATCH -p standard
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --job-name=mace_qe_mh
#SBATCH --output=%x_%j.out

module purge
module use /storage/icds/RISE/sw8/modules
module load anaconda
eval "$(conda shell.bash hook)"
conda activate mace_gpu

cd "${SLURM_SUBMIT_DIR:-$PWD}"

# Keep caches off /storage/home to avoid disk quota [Errno 122]
CACHE_BASE="${TMPDIR:-/tmp}/${USER}_mace_${SLURM_JOB_ID:-local}"
export MPLCONFIGDIR="${CACHE_BASE}/matplotlib"
export XDG_CACHE_HOME="${CACHE_BASE}/xdg"
export TORCH_HOME="${CACHE_BASE}/torch"
mkdir -p "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TORCH_HOME"
mkdir -p ckpt_backup logs/mace_ckpt logs/mace_train logs/mace_results models_finetuned
ls -l --time-style=full-iso logs/mace_ckpt/

# Copy the latest checkpoint every 10 min
( while true; do cp -u logs/mace_ckpt/*.pt ckpt_backup/ 2>/dev/null || true; sleep 600; done ) &
BK=$!
trap 'kill $BK 2>/dev/null || true' EXIT

mace_run_train --config configs/mace_qe_multihead_finetune.yaml \
  --force_mh_ft_lr True --lr 0.0003 --ema_decay 0.99 \
  --max_num_epochs 120 --restart_latest

cp -u logs/mace_ckpt/*.pt ckpt_backup/ 2>/dev/null || true
cp -u logs/mace_ckpt/*.model ckpt_backup/ 2>/dev/null || true
cp -u models_finetuned/*.model ckpt_backup/ 2>/dev/null || true
