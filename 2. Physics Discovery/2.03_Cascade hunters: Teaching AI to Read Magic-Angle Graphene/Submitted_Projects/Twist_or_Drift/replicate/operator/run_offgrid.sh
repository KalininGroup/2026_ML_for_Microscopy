#!/bin/bash
# New solver point from the organisers' notebook 03. All energies in meV.
set -euo pipefail
: "${SOLVER_ROOT:?Set SOLVER_ROOT to the checked out tbg-ipt repository}"
: "${CASCADE_HUNTERS_DATA:?Set the local dataset path}"
: "${IPT_NPROC:=4}"
export IPT_NPROC IPT_TERMS=lmf OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export IPT_PARAMS="$PWD/offgrid-params.json"
python - <<'PY'
from cascade_hunters.params import write_params
import os
print(write_params(os.environ['IPT_PARAMS'],theta=1.05,eps=5.5,w0w1=0.8)['point'])
PY
python -u "$SOLVER_ROOT/src/sweep.py" --start 0 --stop 4 --step 0.1 --T 11.6 --sample_len 6 --maxit 200 --dir runs/ipt_105_55_08
