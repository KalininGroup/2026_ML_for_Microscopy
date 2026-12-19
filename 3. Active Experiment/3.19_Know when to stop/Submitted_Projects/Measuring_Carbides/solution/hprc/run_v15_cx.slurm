#!/bin/bash
#SBATCH --job-name=mh3_v15cx
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-34
#SBATCH --output=%x_%A_%a.out
# V15_PLAN.md: the v5 arms; the cross-specimen calibration models also measure the other
# training specimen's extras (--cs-extras); arm B also records BatchNorm-adapted
# readings (--bn-adapt 16). Tasks 0-24: arm = B C D E F (task / 5), seed = task % 5.
# Tasks 25-34: replication, arm B (25-29) and arm E (30-34), seeds 5-9.
# Smoke test: sbatch --array=0,15 --export=ALL,ITERS=30,TAG=smoke_ run_v15_cx.slurm
source "$SCRATCH/michack3/code/solution/hprc/_env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
ITERS=${ITERS:-1500}; TAG=${TAG:-}
T=${SLURM_ARRAY_TASK_ID:-0}
if [ "$T" -lt 25 ]; then ARMS=(B C D E F); ARM=${ARMS[$((T / 5))]}; SEED=$((T % 5))
elif [ "$T" -lt 30 ]; then ARM=B; SEED=$((T - 20)); else ARM=E; SEED=$((T - 25)); fi
W="$MH3/weights"
case $ARM in
  B) OPTS="--arch resnet50 --weights $W/resnet50_imagenet-micronet.pth --bn-adapt 16" ;;
  C) OPTS="--arch resnet50 --weights $W/resnet50_micronet.pth --shift" ;;
  D) OPTS="--arch resnet50 --weights $W/resnet50_micronet.pth --shift --frac-w 2" ;;
  E) OPTS="--arch vitb14 --weights $W/dinov2_vitb14_pretrain.pth --shift" ;;
  F) OPTS="--arch resnet50 --weights $W/resnet50_imagenet-micronet.pth --frac-w 2" ;;
esac
name="${TAG}v15cx_${ARM}_s${SEED}"
mkdir -p "$MH3/runs" "$MH3/logs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python evaluate_v3.py --variant v2 --seed "$SEED" --iters "$ITERS" $OPTS --cs-extras \
  --test-extras "$MH3/extras" --out "$MH3/runs/$name" --allow-replay-mismatch \
  > "$MH3/logs/$name.log" 2>&1
echo "exit $?"; tail -3 "$MH3/logs/$name.log"
