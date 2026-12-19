#!/usr/bin/env bash
# Task 2.3 pipeline. Usage:
#   DATA_DIR=/path/to/huggingface_cascade-hunters bash run.sh quick   # ~1 min: re-score dev CSVs, id/grid checks, CNN re-run from weights/
#   DATA_DIR=/path/to/huggingface_cascade-hunters bash run.sh full    # ~35-45 min: regenerate simulations, retrain, everything
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
: "${DATA_DIR:?set DATA_DIR to the cascade-hunters data folder (pseudo/, theory/, experiment/)}"
export DATA_DIR CASCADE_HUNTERS_DATA="$DATA_DIR" OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p cache/sim predictions/real_fits figures results
MODE=${1:-quick}
if [ "$MODE" = quick ]; then
  $PY -I src/quick_check.py cnn
  exit 0
fi
$PY -I src/baseline_run.py                                   # 1. organiser baseline on dev (+ test), official scorer
for s in 1 2 3; do OMP_NUM_THREADS=1 $PY -I src/gen.py $s 40000 cache/sim/train_$s.npz & done
OMP_NUM_THREADS=1 $PY -I src/gen.py 999 6000 cache/sim/val.npz & wait   # 2. 120k + 6k simulated pseudo-experiments
$PY -I src/nn.py 0 4                                         # 3. CNN posterior over the 86 grid cascades (writes cache/cnn_seed0.pt)
$PY -I src/predict.py                                        # 4. dev / synthetic-val scores, test submission
$PY -I src/evalfit.py                                        # 5. physics template fit on dev (independent method)
$PY -I src/real.py                                           # 6. real experiments + CT-QMC reference
$PY -I src/features_compare.py                               # 7. pinned-window feature comparison
$PY -I src/summarize.py                                      # 8. results.json (written to the deliverable root)
OMP_NUM_THREADS=1 $PY -I src/_checks/leak_check.py          # 9a. dev vs training-simulation overlap check
OMP_NUM_THREADS=3 $PY -I src/make_figures.py                # 9. figures
$PY -I src/quick_check.py
