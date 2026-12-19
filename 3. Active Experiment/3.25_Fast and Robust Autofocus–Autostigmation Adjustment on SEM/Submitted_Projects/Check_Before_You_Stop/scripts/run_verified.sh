#!/usr/bin/env bash
# Verified-stop experiments on SEM-FASTGym. Usage:
#   bash scripts/run_verified.sh            # 5-fold CV, all folds
#   bash scripts/run_verified.sh 0          # fold 0 only (quick first check)
#   BENCH=v1_session bash scripts/run_verified.sh   # session split (needs configs/folds_session.json)
set -eo pipefail
W=${WORKERS:-$(python -c "import os; print(max(1, os.cpu_count()-1))")}
BENCH=${BENCH:-v1}
FOLDS=${1:-}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 SEM_FASTGYM_BENCH=$BENCH
FOLD_ARGS=(); [ -n "$FOLDS" ] && FOLD_ARGS=(--folds $FOLDS)

if [ ! -f outputs/.caches_done ]; then
  python -m baselines.tables --workers "$W"
  python -m baselines.tables_open --workers "$W"
  python -m baselines.frames_open --workers "$W"
  python -m baselines.tables_open --workers "$W" --add-median
  touch outputs/.caches_done
fi

METHODS="hill_climb hill_climb_verified quadratic_line_search quadratic_line_search_budgetstop quadratic_line_search_verified_nobudget quadratic_line_search_verified quadratic_line_search_verified_strict hill_climb_verified_strict"
for CAP in 50 25; do
  python scripts/run_baselines.py --bench "$BENCH" --main-budget "$CAP" --methods $METHODS \
      --workers "$W" --no-plot "${FOLD_ARGS[@]}"
done
if [ "$BENCH" = "v1_session" ]; then python scripts/summarize_verified.py --session; else python scripts/summarize_verified.py; fi
