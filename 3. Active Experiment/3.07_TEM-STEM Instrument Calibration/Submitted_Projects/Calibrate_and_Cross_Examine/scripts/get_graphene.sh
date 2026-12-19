#!/bin/sh
# Fetches the real HAADF-STEM video of Si-doped graphene that the hackathon ships for challenge 2.2 (Valleti, Ziatdinov and Kalinin,
# Sci. Adv. 7, eabd5084, 2021), for track B. It is not part of this repository.
set -e
cd "$(dirname "$0")/.."
mkdir -p external/graphene && cd external/graphene
BASE="https://raw.githubusercontent.com/KalininGroup/2026_ML_for_Microscopy/main/2.%20Physics%20Discovery/2.2%20Graphen%20Force-Field%20Discovery/data"
for f in 3DStack13-1-exp.npy 3DStack13-1-coord.npy; do
  [ -f "$f" ] || curl -fsSL -o "$f" "$BASE/$f"
done
echo "graphene video ready: $(ls -1 | wc -l) files"
