#!/bin/bash
# SAM training job for ISAAC (Slurm). Submit from the repo root, after segmentation/isaac/setup.sh:
#   sbatch --account=<acct> --partition=<gpu partition> --qos=<qos> segmentation/isaac/train.sbatch test   # ~10 min check
#   sbatch --account=<acct> --partition=<gpu partition> --qos=<qos> segmentation/isaac/train.sbatch full   # the real run
# Extra train.py options go after the name, e.g. ... train.sbatch full --batch 2
# To train longer or after a time-limit kill: submit the same command again (it resumes; raise MINUTES to go further).
#SBATCH --job-name=sam-train
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH --time=10:00:00
#SBATCH --output=runs/sam/slurm-%j.out
set -eo pipefail  # no -u: conda activate scripts read unset variables
NAME=${1:?test or a run name}; shift
cd "${SLURM_SUBMIT_DIR:-.}"
export MICROSAM_CACHEDIR=${MICROSAM_CACHEDIR:-$HOME/.cache/micro_sam}
export PYTHONPATH=src PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
MINUTES=${MINUTES:-480}  # training minutes, counted across restarts; keep below --time with ~1 h spare for startup and scoring
WORKERS=$(( ${SLURM_CPUS_PER_TASK:-16} - 2 ))  # frame makers: ~0.3-0.5 s of one core per frame, so the GPU waits on them

command -v conda >/dev/null || module load anaconda3 2>/dev/null || module load miniforge3 2>/dev/null || true
eval "$(conda shell.bash hook)"
conda activate microsam
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA: wrong partition or CPU build of PyTorch'; print(torch.cuda.get_device_name(0))"
echo "job $SLURM_JOB_ID on $(hostname), $WORKERS workers, $MINUTES training minutes"

if [ "$NAME" = test ]; then
  python -m microscopy.segment.train --name test --steps 50 --val-frames 12 --workers "$WORKERS" "$@"
else
  python scripts/train_supervised.py --name "$NAME" --minutes "$MINUTES" --val-every 500 --val-frames 144 \
    --workers "$WORKERS" "$@"
fi
