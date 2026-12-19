#!/bin/bash
# One-time setup on an ISAAC LOGIN node (it has internet; compute nodes usually do not).
#   bash segmentation/isaac/setup.sh /path/to/SAM-full-training-for-google-drive-*.zip
# Run from the repo root. Safe to rerun: finished steps are skipped.
set -eo pipefail  # no -u: conda activate scripts read unset variables
ZIP=${1:?give the path to the SAM-full-training Google Drive zip}
export MICROSAM_CACHEDIR=${MICROSAM_CACHEDIR:-$HOME/.cache/micro_sam}

# 1. Conda. If `conda` is missing, load the cluster's module first (`module avail` lists it, e.g. anaconda3 / miniforge).
command -v conda >/dev/null || { echo "conda not found: module load <conda module>, then rerun"; exit 1; }
eval "$(conda shell.bash hook)"

# 2. Model software with the CUDA build of PyTorch. The login node has no GPU, so conda must be told CUDA exists,
#    or it installs the CPU build. 12.6 works with any driver from CUDA 12.6 up (check: nvidia-smi on a GPU node).
if ! conda env list | grep -q '^microsam '; then
  CONDA_OVERRIDE_CUDA=${CUDA_VERSION_OVERRIDE:-12.6} conda env create -f segmentation/environment.yml
fi
conda activate microsam
python -c "import torch; v = torch.version.cuda; print('torch', torch.__version__, 'cuda build', v); assert v, 'CPU build of PyTorch: remove the env and rerun'"

# 3. Meta's SAM ViT-B weights (375 MB), downloaded now because the job cannot.
PYTHONPATH=src python -c "from micro_sam.util import get_sam_model; get_sam_model(model_type='vit_b', device='cpu'); print('SAM weights in', '$MICROSAM_CACHEDIR')"

# 4. Recordings -> runs/sam/train/<specimen>/<seed>/
if [ "$(ls runs/sam/train/*/*/shots.jsonl 2>/dev/null | wc -l)" -ne 24 ]; then
  tmp=$(mktemp -d)
  unzip -q "$ZIP" -d "$tmp"
  inner=$(find "$tmp" -name sam-training-recordings.zip | head -1)
  echo "expect ca6e1c4595bd773f031fc533165c2311eb6c9208257d1f3e5343c5ebbc388f57"
  sha256sum "$inner"
  unzip -q -o "$inner"
  tilt=$(find "$tmp" -name sam-tilt-test.zip | head -1)
  [ -n "$tilt" ] && unzip -q -o "$tilt"
  rm -rf "$tmp"
fi
n=$(ls runs/sam/train/*/*/shots.jsonl | wc -l)
echo "recordings: $n of 24"
[ "$n" -eq 24 ] || { echo "wrong count: check where the zip unpacked"; exit 1; }
echo "Setup OK. Next: sbatch --account=<acct> --partition=<gpu partition> --qos=<qos> segmentation/isaac/train.sbatch test"
