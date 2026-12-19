#!/bin/bash
# Off-grid tbg-ipt sweep at a chosen (theta, eps, w0/w1); adapted from the organisers' notebook 03 and the
# operator-supplied run_offgrid.sh (same solver switches: lmf mean field, T = 11.6 K, sample_len 6, maxit 200).
# Energies in meV. Resumable: pass the first filling still to compute and the previous point as seed.
#   SOLVER_ROOT=/path/to/tbg-ipt CASCADE_HUNTERS_DATA=/path/to/data \
#   bash scripts/solver_offgrid.sh 1.05 6.0 0.8 0.0 4.0 work/solver_runs/ipt_105_60_08 [seed.npz]
set -euo pipefail
THETA=$1; EPS=$2; W0W1=$3; START=$4; STOP=$5; OUT=$6; SEED=${7:-}
: "${SOLVER_ROOT:?Set SOLVER_ROOT to the checked out tbg-ipt repository}"
: "${CASCADE_HUNTERS_DATA:?Set the local dataset path}"
: "${IPT_NPROC:=8}"
mkdir -p "$OUT"
export IPT_NPROC IPT_TERMS=lmf OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export IPT_PARAMS="$OUT/params.json"
python - "$THETA" "$EPS" "$W0W1" <<'PY'
import os, sys
from cascade_hunters.params import write_params
t, e, w = map(float, sys.argv[1:4])
print(write_params(os.environ["IPT_PARAMS"], theta=t, eps=e, w0w1=w)["point"])
PY
ARGS=(--start "$START" --stop "$STOP" --step 0.1 --T 11.6 --sample_len 6 --maxit 200 --dir "$OUT")
if [ -n "$SEED" ]; then ARGS+=(--seed "$SEED"); fi
python -u "$SOLVER_ROOT/src/sweep.py" "${ARGS[@]}"
