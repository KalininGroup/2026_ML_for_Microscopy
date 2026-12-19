#!/bin/bash
# Run one job in the foreground (keep the window open until it finishes).
#   wsl -d Ubuntu -- bash <path to repo>/gpaw/run_fg.sh relax.py SiC3
set -eo pipefail
cd "$(dirname "$0")"
source "$HOME/gpaw-env/bin/activate"
mkdir -p logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$@" --dry-run
label="$(basename "$1" .py)_$2"
mpiexec -n 8 gpaw python -- "$@" 2>&1 | tee "logs/${label}.out"
