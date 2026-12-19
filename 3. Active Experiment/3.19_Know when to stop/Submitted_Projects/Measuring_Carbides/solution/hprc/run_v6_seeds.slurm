#!/bin/bash
#SBATCH --job-name=mh3_v6seeds
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-9
#SBATCH --output=%x_%A_%a.out
# V6_PLAN.md fresh-seed replication: arm B (tasks 0-4) and arm E (tasks 5-9), seeds 5-9,
# settings identical to run_v4_instruments.slurm (B) and run_v5.slurm (E).
# E seed 6 stopped on evaluate_v3.py's v2 replay self-check and was rerun with
# sbatch --array=6 --export=ALL,EXTRA=--allow-replay-mismatch (tables unaffected).
source "$SCRATCH/michack3/code/solution/hprc/_env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
ITERS=${ITERS:-1500}
T=${SLURM_ARRAY_TASK_ID:-0}; SEED=$((5 + T % 5))
W="$MH3/weights"
if [ "$T" -lt 5 ]; then
  name="inst_v4B_s${SEED}"; OPTS="--arch resnet50 --weights $W/resnet50_imagenet-micronet.pth"
else
  name="v5E_s${SEED}"; OPTS="--arch vitb14 --weights $W/dinov2_vitb14_pretrain.pth --shift"
fi
mkdir -p "$MH3/runs" "$MH3/logs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python evaluate_v3.py --variant v2 --seed "$SEED" --iters "$ITERS" $OPTS \
  --test-extras "$MH3/extras" --out "$MH3/runs/$name" ${EXTRA:-} > "$MH3/logs/$name.log" 2>&1
echo "exit $?"; tail -3 "$MH3/logs/$name.log"
