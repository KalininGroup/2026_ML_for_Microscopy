#!/usr/bin/env bash
# Reproduce the whole entry on one machine. CPU only; no GPU, no cluster.
# Expects the three Zenodo archives unpacked under data/ (see README.md).
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}"
mkdir -p results figures

echo "[1/5] affine convention control (fast)"
python -I src/test_affine.py

echo "[2/5] null tests through the production entry point (fast)"
python -I src/run_nulls.py

echo "[3/5] planted-truth and corruption battery (~12 min on 3 cores)"
python -I src/run_plants.py --n1 24 --n1w 12 --n2 12 --n3 12 --n4 12 --nc 6 --workers 3

echo "[4/5] real cryoSXT / cryoET pairs, n = 3 slabs (~15 min)"
python -I src/run_real.py

echo "[5/5] mutual-information baseline and figures"
python -I src/run_baseline_mi.py || echo "  baseline skipped (SimpleITK missing?)"
python -I src/make_figures.py

echo "done. Results in results/, figures in figures/."
