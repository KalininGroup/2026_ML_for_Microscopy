#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

nice -n 10 uv run --with numpy --with scipy --with matplotlib --with pytest pytest -q
nice -n 10 uv run --with numpy --with scipy --with matplotlib --with pytest python bdf_check.py
nice -n 10 uv run --with numpy --with scipy --with matplotlib --with pytest python sensitivity.py
nice -n 10 uv run --with numpy --with scipy --with matplotlib --with pytest python draws.py
nice -n 10 uv run --with numpy --with scipy --with matplotlib --with pytest python dashboard.py
