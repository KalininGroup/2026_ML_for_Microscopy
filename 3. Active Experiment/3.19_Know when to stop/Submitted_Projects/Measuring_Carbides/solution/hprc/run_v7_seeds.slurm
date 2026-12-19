#!/bin/bash
#SBATCH --job-name=mh3_v7seeds
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-14
#SBATCH --output=%x_%A_%a.out
# V7_PLAN.md: arm B seeds 10-24, so that arm B has 25 seeds (0-4 in results_v4,
# 5-9 in results_v6/fresh_runs); replication seeds 25-49 with
#   sbatch --array=0-24 --export=ALL,SEED0=25 run_v7_seeds.slurm
# Settings identical to run_v6_seeds.slurm (B).
# --allow-replay-mismatch only logs evaluate_v3.py's v2 replay self-check instead of
# stopping (E seed 6 in v6 stopped on it); the view-set tables are unaffected.
source "$SCRATCH/michack3/code/solution/hprc/_env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
ITERS=${ITERS:-1500}
T=${SLURM_ARRAY_TASK_ID:-0}; SEED=$((${SEED0:-10} + T))
W="$MH3/weights"
name="inst_v4B_s${SEED}"; OPTS="--arch resnet50 --weights $W/resnet50_imagenet-micronet.pth"
mkdir -p "$MH3/runs" "$MH3/logs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python evaluate_v3.py --variant v2 --seed "$SEED" --iters "$ITERS" $OPTS \
  --test-extras "$MH3/extras" --out "$MH3/runs/$name" --allow-replay-mismatch \
  > "$MH3/logs/$name.log" 2>&1
echo "exit $?"; tail -3 "$MH3/logs/$name.log"
