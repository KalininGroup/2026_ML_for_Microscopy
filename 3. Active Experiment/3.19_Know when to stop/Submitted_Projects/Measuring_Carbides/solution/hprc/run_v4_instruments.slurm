#!/bin/bash
#SBATCH --job-name=mh3_v4inst
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-9
#SBATCH --output=%x_%A_%a.out
# V4_INSTRUMENT_PLAN.md test 1: v4 arm C (tasks 0-4) and arm B (tasks 5-9), seeds 0-4,
# exactly as run_v4.slurm, plus measurement of the held-out specimen's acquisitions on
# other microscopes (prepare_full.py output in $MH3/extras, never trained on).
# Smoke test: sbatch --array=0 --export=ALL,ITERS=30,TAG=smoke_ run_v4_instruments.slurm
source "$SCRATCH/michack3/code/solution/hprc/_env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
ITERS=${ITERS:-1500}; TAG=${TAG:-inst_}
T=${SLURM_ARRAY_TASK_ID:-0}; SEED=$((T % 5))
W="$MH3/weights"
if [ "$T" -lt 5 ]; then
  NAME=C; OPTS="--arch resnet50 --weights $W/resnet50_micronet.pth --shift"
else
  NAME=B; OPTS="--arch resnet50 --weights $W/resnet50_imagenet-micronet.pth"
fi
name="${TAG}v4${NAME}_s${SEED}"
mkdir -p "$MH3/runs" "$MH3/logs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python evaluate_v3.py --variant v2 --seed "$SEED" --iters "$ITERS" $OPTS \
  --test-extras "$MH3/extras" --out "$MH3/runs/$name" > "$MH3/logs/$name.log" 2>&1
echo "exit $?"; tail -3 "$MH3/logs/$name.log"
