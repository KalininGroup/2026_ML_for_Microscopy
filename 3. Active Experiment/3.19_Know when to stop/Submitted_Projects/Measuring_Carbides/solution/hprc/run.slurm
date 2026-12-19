#!/bin/bash
#SBATCH --job-name=mh3_run
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=03:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=120G
#SBATCH --output=%x_%j.out
# One A100, every (variant, seed) run as its own process (the U-Net is small, so the
# runs share the GPU), or one seed per array task (--array=0-4). Override with: sbatch --export=ALL,ITERS=30,SEEDS=0,TAG=smoke_ run.slurm
source "$SCRATCH/michack3/code/solution/hprc/_env.sh"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
ITERS=${ITERS:-1500}; SEEDS=${SEEDS:-${SLURM_ARRAY_TASK_ID:-"0 1 2 3 4"}}; VARIANTS=${VARIANTS:-"v2 v3"}; TAG=${TAG:-}
mkdir -p "$MH3/runs" "$MH3/logs"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PIDS=()
for v in $VARIANTS; do
  for s in $SEEDS; do
    name="${TAG}${v}_s${s}"
    python evaluate_v3.py --variant "$v" --seed "$s" --iters "$ITERS" \
      --extras "$MH3/extras" --out "$MH3/runs/$name" > "$MH3/logs/$name.log" 2>&1 &
    PIDS+=($!)
  done
done
( while sleep 300; do nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader; done ) &
MON=$!
wait "${PIDS[@]}"
kill $MON 2>/dev/null
for f in "$MH3"/logs/${TAG}v*_s*.log; do echo "== $f"; tail -3 "$f"; done
