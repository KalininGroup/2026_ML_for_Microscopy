#!/usr/bin/env bash
# Set up a TU Wien JupyterHub account for training and agent runs, in one go (T11).
#
#     cd ~/<your clone>/microscopy-hackathon-3 && bash scripts/setup_hub.sh
#
# Safe to rerun: every step checks first and skips what is already done.
#   1. PyTorch 2.14.1 for CUDA 12.6, plus the matching torchvision. The hub ships a
#      torchvision built for CUDA 13.2, which breaks every run if it stays.
#   2. The Python packages from requirements.txt.
#   3. The data: downloads the 131 MB image part of Zenodo 11224127, converts it,
#      and checks that it matches data/splits/split_v2.json.
#   4. A 1-epoch smoke test on the GPU (skip with SMOKE=0).
# Then it prints the two export lines to paste into every new terminal.
#
# Environment: MH3_DATA (default ~/mh3data) is where the data goes.
# On a machine without an NVIDIA GPU, step 1 and the smoke test are skipped.

set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="${MH3_DATA:-$HOME/mh3data}"
RAW="$REPO/data/raw"
SPLIT="$REPO/data/splits/split_v2.json"
cd "$REPO"

step() { printf '\n== %s\n' "$*"; }

# --user only where the Python environment itself is read-only (the hub's system
# Python); inside a writable conda env or venv, install into that environment.
if python -c 'import os, sysconfig, sys; sys.exit(0 if os.access(sysconfig.get_paths()["purelib"], os.W_OK) else 1)'; then
    PIP_USER=""
else
    PIP_USER="--user"
fi

step "1/4 PyTorch"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
    want="2.14.1+cu126 0.29.1+cu126 True"
    have="$(python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())' 2>/dev/null || true)"
    if [ "$have" = "$want" ]; then
        echo "already installed: $have"
    else
        echo "found: ${have:-none}; installing torch 2.14.1 + torchvision 0.29.1 for CUDA 12.6"
        pip install $PIP_USER -q torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
        pip install $PIP_USER -q --no-deps --force-reinstall torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126
        have="$(python -c 'import torch, torchvision; print(torch.__version__, torchvision.__version__, torch.cuda.is_available())')"
        [ "$have" = "$want" ] || { echo "ERROR: expected '$want', got '$have'"; exit 1; }
        echo "ok: $have"
    fi
else
    echo "no NVIDIA GPU here: skipped (install torch yourself, see README)"
fi

step "2/4 Python packages"
pip install $PIP_USER -q -r requirements.txt
echo "ok"

step "3/4 Data in $DATA"
if [ -f "$DATA/processed/images/170.png" ] && [ -f "$DATA/processed/masks/170.png" ]; then
    echo "already there"
else
    [ -d "$RAW/extracted/Data" ] || python scripts/standin_data/fetch_data.py --out "$RAW"
    python scripts/standin_data/prepare_data.py --src "$RAW/extracted/Data" --out "$RAW/benchmark"
    python scripts/standin_data/to_plan_format.py --bench "$RAW/benchmark" --out "$DATA"
fi
MH3_DATA="$DATA" python - "$SPLIT" <<'EOF'
import json, sys
sys.path.insert(0, "src")
from mh3.data import load_pair, load_split
split = load_split(sys.argv[1])
ids = split["train"] + split["val"] + split["test"]
for sid in ids:
    image, mask = load_pair(sid)
    assert image.shape == mask.shape == (512, 512), sid
print(f"ok: {len(split['train'])} train / {len(split['val'])} val / {len(split['test'])} test fields load, "
      f"split {sys.argv[1].split('/')[-1]}")
EOF

step "4/4 Smoke test (1 epoch, no logbook row)"
if [ "${SMOKE:-1}" = "1" ] && command -v nvidia-smi >/dev/null 2>&1; then
    MH3_DATA="$DATA" MH3_SPLIT="$SPLIT" MH3_RESULTS="$HOME/results-smoke" \
        python scripts/run_experiment.py --track smoke --max-epochs 1 --no-log | grep -E '^status|iou_martensite'
else
    echo "skipped"
fi

cat <<EOF

Setup done. Paste this into every new terminal before running anything:

    export MH3_DATA=$DATA MH3_SPLIT=$SPLIT

EOF
