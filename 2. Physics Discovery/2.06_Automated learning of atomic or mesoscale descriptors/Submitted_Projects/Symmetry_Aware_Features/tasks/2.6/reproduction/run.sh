#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
echo 'c3f1f6bb9d04829bfd1afb83836d974be0dcb092b13c86c0b083cb02199ece8f  inputs/IMC21.ipynb' | sha256sum -c -
mkdir data models results
python3 lattices.py fit replay
python3 spatial_score.py fit replay
