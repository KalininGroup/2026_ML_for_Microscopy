#!/usr/bin/env bash
# End-to-end reproduction on one machine of what .github/workflows/pipeline.yml runs on GitHub Actions:
# checks -> task 2 (dev, calibration, test submission) -> task 3 -> report.
# Needs the dataset (huggingface.co/datasets/omniscale-ai/cascade-hunters, downloaded on first use, or
# CASCADE_HUNTERS_DATA=/path/to/local/copy). Set WORKERS to your number of cores.
set -euo pipefail
WORKERS=${WORKERS:-8}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

# 0. Blocking checks (fail fast if an assumption of the architecture does not hold on this data)
python -m cascade_hunters.hunt.checks g0 --split test --out results/g0_test.json   # current channel noise-free?
python -m cascade_hunters.hunt.checks g0 --split dev --out results/g0_dev.json
python -m cascade_hunters.hunt.checks g1 --n 1 --out results/g1.json                # operator == generator

# 1. Task 2: fit dev (answers known), calibrate tau on it, score; then the test submission.
#    Fits are cached per map in .hunt_cache/<split>; the decision is recomputed from the cache.
python -m cascade_hunters.hunt.predict --split dev --out submissions/hunter_dev.csv --workers "$WORKERS"
python -m cascade_hunters.hunt.calibrate --cache .hunt_cache/dev --save models/calibration.json
python -m cascade_hunters.hunt.predict --split dev --require_cached --workers 1 --out submissions/hunter_dev.csv
python -m cascade_hunters.score submissions/hunter_dev.csv
python -m cascade_hunters.hunt.predict --split test --out submissions/hunter_test.csv --workers "$WORKERS"

# 2. Task 3: real panels (blind; the measured twist angle is only read afterwards) and the IPT vs QMC bias
WORKERS="$WORKERS" bash scripts/run_task3.sh

# 3. One report
python -m cascade_hunters.hunt.report --out results/REPORT.md
