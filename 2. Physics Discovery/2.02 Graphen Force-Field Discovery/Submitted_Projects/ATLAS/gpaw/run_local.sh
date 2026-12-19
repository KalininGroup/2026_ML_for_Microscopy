#!/bin/bash
# Run on your own PC (WSL), in the background; keeps going if you close the terminal.
#   bash run_local.sh relax.py SiC3
#   bash run_local.sh rattle.py SiC3
set -eo pipefail
cd "$(dirname "$0")"
source "$HOME/gpaw-env/bin/activate"
mkdir -p logs
NPROC=8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$@" --dry-run
label="$(basename "$1" .py)_$2"
setsid nohup mpiexec -n "$NPROC" gpaw python -- "$@" > "logs/${label}.out" 2>&1 < /dev/null &
echo "started ${label} (PID $!) -> logs/${label}.out ; progress: tail -f logs/bfgs_$2.log"
