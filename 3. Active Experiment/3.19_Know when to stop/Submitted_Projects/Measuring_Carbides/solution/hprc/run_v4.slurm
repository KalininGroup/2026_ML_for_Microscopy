#!/bin/bash
#SBATCH --job-name=mh3_v4
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-14
#SBATCH --output=%x_%A_%a.out
# v4 arms (V4_PLAN.md): one (arm, seed) per array task; task = 5 * arm + seed.
# Smoke test: sbatch --array=0 --export=ALL,ITERS=30,TAG=smoke_ run_v4.slurm
source "$SCRATCH/michack3/code/solution/hprc/_env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
ITERS=${ITERS:-1500}; TAG=${TAG:-}
T=${SLURM_ARRAY_TASK_ID:-0}; ARM=$((T / 5)); SEED=$((T % 5))
W="$MH3/weights"
case $ARM in
  0) NAME=A; OPTS="--arch resnet50 --weights $W/resnet50_micronet.pth" ;;
  1) NAME=B; OPTS="--arch resnet50 --weights $W/resnet50_imagenet-micronet.pth" ;;
  2) NAME=C; OPTS="--arch resnet50 --weights $W/resnet50_micronet.pth --shift" ;;
esac
name="${TAG}v4${NAME}_s${SEED}"
mkdir -p "$MH3/runs" "$MH3/logs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python evaluate_v3.py --variant v2 --seed "$SEED" --iters "$ITERS" $OPTS \
  --out "$MH3/runs/$name" > "$MH3/logs/$name.log" 2>&1
echo "exit $?"; tail -3 "$MH3/logs/$name.log"
