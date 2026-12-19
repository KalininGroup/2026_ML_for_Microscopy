#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
: "${MASK_ARCHIVES:?Set MASK_ARCHIVES}" "${MASK_SEM:?Set MASK_SEM}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python3 scripts/extract.py
python3 scripts/features.py all --jobs "${JOBS:-1}"
python3 scripts/quality.py development --jobs "${JOBS:-1}"
python3 scripts/quality.py reserved --jobs "${JOBS:-1}"
python3 scripts/rerank.py
