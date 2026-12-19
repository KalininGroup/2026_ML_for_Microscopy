#!/usr/bin/env bash
# Creates ~/venvs/grainfuse (CPU-only PyTorch) and fetches pinned DINOv2 / SAM 2.1 code and weights to ~/models/grainfuse. Nothing is written inside the repository. sam2 is installed with --no-build-isolation so the CPU torch build is reused.
set -euo pipefail
VENV=~/venvs/grainfuse
MODELS=~/models/grainfuse
python3 -m venv "$VENV"
"$VENV/bin/python" -m pip install --upgrade pip
# CPU-only PyTorch (196.3 MB + 1.7 MB). Expected sha256 for torch 2.14.1+cpu cp312: 5a6363570c753812540a05eb82380e329469cbe668643e88111414c12627711f
"$VENV/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.1 torchvision==0.29.1
"$VENV/bin/python" -m pip install -r "$(dirname "$0")/../requirements-grainfuse.txt"
mkdir -p "$MODELS/src" "$MODELS/weights"
# Official SAM 2 code at a pinned commit (the PyPI package named "sam2" is a third-party fork and must NOT be used). Skip the CUDA build.
git clone https://github.com/facebookresearch/sam2 "$MODELS/src/sam2" && git -C "$MODELS/src/sam2" checkout 2b90b9f5ceec907a1c18123530e92e794ad901a4
# --no-build-isolation: sam2 lists torch as a build requirement; isolation would download the default (CUDA) torch from PyPI. Use the installed CPU torch instead.
SAM2_BUILD_CUDA=0 "$VENV/bin/python" -m pip install --no-deps --no-build-isolation -e "$MODELS/src/sam2"
# DINOv2 code at a pinned commit (loaded locally, no runtime GitHub download)
git clone https://github.com/facebookresearch/dinov2 "$MODELS/src/dinov2" && git -C "$MODELS/src/dinov2" checkout 7764ea0f912e53c92e82eb78a2a1631e92725fc8
# Weights. Sizes from HTTP headers: DINOv2 ViT-S/14 88,283,115 bytes; SAM 2.1 Hiera-Tiny 156,008,466 bytes. No published hashes: record sha256 after download.
curl -L -o "$MODELS/weights/dinov2_vits14_pretrain.pth" https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
curl -L -o "$MODELS/weights/sam2.1_hiera_tiny.pt" https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
( cd "$MODELS/weights" && sha256sum *.pth *.pt | tee SHA256SUMS.txt && stat -c '%n %s' *.pth *.pt )
"$VENV/bin/python" -m pip freeze > "$MODELS/pip_freeze.txt"
echo "Done. DINOv3 is deliberately not installed."
