#!/usr/bin/env bash
# Replay: recompute every number from the shipped evidence files (about 1 minute on 4 cores).
# REGENERATE=1 first rebuilds the 1,836 twin movies with TEM-view into fresh folders (Node.js 20+, about 30 min).
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # avoids thread oversubscription (about 50x slower)
python -m compileall -q forensics tests
WITH_SIMULATOR=${REGENERATE:-0} bash setup_external.sh
DATA=external/TEM-view-hackathon-2026/challenges/05-sample-instrument-beam/data
if [ "${REGENERATE:-0}" = "1" ]; then
  RUN=data/regen_$(date +%Y%m%d_%H%M%S)
  export TEMVIEW_ROOT=$PWD/external/TEM-view TWIN_DIR=$PWD/$RUN/twin FEAT_DIR=$PWD/$RUN/features
  mkdir -p "$TWIN_DIR" "$FEAT_DIR"
  pids=()
  for s in 11 12 13 14; do python forensics/generate.py --out "$TWIN_DIR" --n 420 --seed $s & pids+=($!); done
  for s in 21 22; do python forensics/generate.py --out "$TWIN_DIR" --n 160 --seed $s --specimen bio & pids+=($!); done
  for s in 23 24; do python forensics/generate.py --out "$TWIN_DIR" --n 110 --seed $s --specimen bio & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p"; done          # any failed worker stops the run
  for s in 11 12 13 14 21 22 23 24; do test -s "$TWIN_DIR/meta_$s.jsonl" || { echo "seed $s missing"; exit 1; }; done
  cat "$TWIN_DIR"/meta_1?.jsonl | grep -v '"specimen": "bio"' > "$TWIN_DIR/meta_nonbio.jsonl"
  cat "$TWIN_DIR"/meta_2?.jsonl > "$TWIN_DIR/meta_bio.jsonl"
  python forensics/features.py --root "$TWIN_DIR" --meta "$TWIN_DIR/meta_nonbio.jsonl" --out "$FEAT_DIR/twin_nonbio.jsonl" --prefixes 2,3,4,5
  python forensics/features.py --root "$TWIN_DIR" --meta "$TWIN_DIR/meta_bio.jsonl" --out "$FEAT_DIR/twin_bio.jsonl" --prefixes 2,3,4,5
  python forensics/features.py --root "$DATA" --meta "$DATA/cases.csv" --out "$FEAT_DIR/challenge.jsonl" --prefixes 2,3,4,5
  python forensics/fidelity.py outputs      # includes the organizer baseline on the regenerated twin movies
else
  python forensics/fidelity.py outputs --stats-only   # keeps the shipped baseline-on-twin result (needs the movies)
fi
python forensics/study.py outputs
python forensics/final.py outputs
python forensics/ablation.py outputs
python forensics/alarms.py outputs
python forensics/make_figures.py outputs figures outputs
python -m unittest discover -s tests -v       # tests check the freshly written outputs
echo "done: outputs/predictions.csv"
