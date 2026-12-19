#!/bin/bash
# bash run.sh SCRIPT [arguments]      e.g. bash run.sh option_a.py 800 859      N=4 processes; uses the environment .venv of the repository if there is one
cd "$(dirname "$0")/../.."; [ -f .venv/bin/activate ] && . .venv/bin/activate
export EDMORE="${EDMORE:-$PWD/ext/EDMORE}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
cd challenges/c3_24_sem_resolution; python -W ignore "$@" 2>&1 | grep -v -i warn
