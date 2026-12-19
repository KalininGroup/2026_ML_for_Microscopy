#!/bin/bash
# Everything, in order. 4 processes, about one minute.
set -e
cd "$(dirname "$0")"; mkdir -p results
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python checks.py; python measured.py; python scenarios.py 200; python predictor.py 30; python robust.py; python figure.py
