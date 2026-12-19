#!/bin/sh
# Make predictions.csv for the blind test with the merged TipSentinel detector (Linux/macOS/Git Bash).
#   sh run_blind.sh <extracted blind-test package folder> [out.csv]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PKG="$(cd "${1:?give the extracted blind-test package folder}" && pwd)"
OUT="${2:-$HERE/predictions.csv}"
TAU=0.5   # official score.py calibrate, pooled 40 clean train+val scans, FAR 0.05
cd "$PKG"
PYTHONPATH="$HERE" OPENBLAS_NUM_THREADS=1 sh setup_env.sh python -B code/evaluation/blind_submit.py \
  --detector tipsentinel.detector:TipSentinelDetector \
  --manifest data/blind_test/manifest.json --scans data/blind_test --out "$OUT" --tau "$TAU"
echo "wrote $OUT"
