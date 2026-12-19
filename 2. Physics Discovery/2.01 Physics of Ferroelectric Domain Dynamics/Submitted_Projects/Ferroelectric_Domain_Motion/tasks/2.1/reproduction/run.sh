#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
mkdir outputs provenance
python3 code/intake.py
python3 code/measure.py CC DD HH --mode fixed
python3 code/forecast.py dev
python3 code/forecast.py held
python3 code/forecast.py score CC DD HH
