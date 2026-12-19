#!/bin/bash
#SBATCH --job-name=mh3_v5
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-14
#SBATCH --output=%x_%A_%a.out
# v5 arms (V5_PLAN.md): task = 5 * arm + seed; arms 0 = D, 1 = E, 2 = F. Every arm also
# measures the held-out specimen on the other microscopes ($MH3/extras, never trained on).
# Smoke test: sbatch --array=0,5 --export=ALL,ITERS=30,TAG=smoke_ run_v5.slurm
source "$SCRATCH/michack3/code/solution/hprc/_env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
ITERS=${ITERS:-1500}; TAG=${TAG:-}
T=${SLURM_ARRAY_TASK_ID:-0}; ARM=$((T / 5)); SEED=$((T % 5))
W="$MH3/weights"
case $ARM in
  0) NAME=D; OPTS="--arch resnet50 --weights $W/resnet50_micronet.pth --shift --frac-w 2" ;;
  1) NAME=E; OPTS="--arch vitb14 --weights $W/dinov2_vitb14_pretrain.pth --shift" ;;
  2) NAME=F; OPTS="--arch resnet50 --weights $W/resnet50_imagenet-micronet.pth --frac-w 2" ;;
esac
name="${TAG}v5${NAME}_s${SEED}"
mkdir -p "$MH3/runs" "$MH3/logs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python evaluate_v3.py --variant v2 --seed "$SEED" --iters "$ITERS" $OPTS \
  --test-extras "$MH3/extras" --out "$MH3/runs/$name" > "$MH3/logs/$name.log" 2>&1
echo "exit $?"; tail -3 "$MH3/logs/$name.log"
