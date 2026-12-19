#!/bin/sh
# Recompute features for the challenge set and the synthetic sets (Git Bash or any POSIX shell).
set -e
python scripts/extract_features.py --set challenge --out results/raw/feat_challenge.csv --workers 14
for v in "$@"; do
  python scripts/extract_features.py --set sim_data/$v --out results/raw/feat_$v.csv --workers 14
done
