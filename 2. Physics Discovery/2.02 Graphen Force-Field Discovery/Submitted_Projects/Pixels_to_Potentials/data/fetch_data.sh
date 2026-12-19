#!/usr/bin/env bash
# Download the challenge 2.2 data files into this folder.
set -euo pipefail
cd "$(dirname "$0")"
BASE="https://raw.githubusercontent.com/KalininGroup/2026_ML_for_Microscopy/b85e25454eb803710b9c7a911a8737e70e462cf0/2.%20Physics%20Discovery/2.2%20Graphen%20Force-Field%20Discovery/data"
for f in 3DStack13-1-exp.npy 3DStack13-1-coord.npy; do
  [ -f "$f" ] || curl -fL -o "$f" "$BASE/$f"
done
