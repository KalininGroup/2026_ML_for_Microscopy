#!/bin/bash
# Reproduces the test answers. Needs the two parquet files of knc6/microscopygpt-c2db-stem in data/2.08/data.
set -e; cd "$(dirname "$0")"; W="${1:-8}"; mkdir -p ../../outputs/2.08; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[ -f ../../outputs/2.08/solve_loo.json ] || python loo.py "$W"     # about 30 min with 8 processes, only once
python solve.py test "$W"                                          # arrangements fitted to each image
python choose.py test                                              # choice among them
python transfer.py train "$W" full; python transfer.py test "$W" full   # heights seen in the training crystals
python final.py test; python export.py                             # learned heights; leaderboard files and their score
