#!/bin/bash
#SBATCH --job-name=mh3_v11bshift
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-9
#SBATCH --output=%x_%A_%a.out
# V11_PLAN.md: arm B (ImageNet -> MicroNet ResNet-50) with the shift pack, seeds 0-9
# (0-4 main, 5-9 replication). Everything else as the v5 arm B runs.
source "$SCRATCH/michack3/code/solution/hprc/_env.sh"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
ITERS=${ITERS:-1500}
SEED=${SLURM_ARRAY_TASK_ID:-0}
W="$MH3/weights"
name="v11bshift_s${SEED}"
mkdir -p "$MH3/runs" "$MH3/logs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python evaluate_v3.py --variant v2 --seed "$SEED" --iters "$ITERS" \
  --arch resnet50 --weights "$W/resnet50_imagenet-micronet.pth" --shift \
  --test-extras "$MH3/extras" --out "$MH3/runs/$name" --allow-replay-mismatch \
  > "$MH3/logs/$name.log" 2>&1
echo "exit $?"; tail -3 "$MH3/logs/$name.log"
