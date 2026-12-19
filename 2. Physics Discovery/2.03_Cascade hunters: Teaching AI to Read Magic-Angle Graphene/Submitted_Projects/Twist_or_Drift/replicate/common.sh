#!/usr/bin/env bash
# Source from another reconstruction script. Use a separate working copy because upstream tools write results/.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
if [[ ! -f .scratch-experiment ]]; then
    echo 'Create a working copy with python replicate/prepare.py work/research and run the script there.' >&2
    exit 1
fi
: "${CASCADE_HUNTERS_DATA:?Set the absolute path of the inputs folder printed by reproduce.py --task prepare}"
if [[ ! -d "$CASCADE_HUNTERS_DATA/theory/ipt" || "$CASCADE_HUNTERS_DATA" != /* ]]; then
    echo 'Expected an absolute path to the reduced input directory.' >&2
    exit 1
fi
export PYTHONPATH="$PWD/src:$PWD/study:$PWD/extension${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 NUMBA_CACHE_DIR="$PWD/work/numba"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
export OMP_WAIT_POLICY=PASSIVE GOMP_SPINCOUNT=0
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export MPLCONFIGDIR="$PWD/work/matplotlib" MPLBACKEND=Agg
D=${DEVICES:-0,1,2,3}
if [[ ! "$D" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
    echo 'Set DEVICES to a comma-separated list of CUDA indices.' >&2
    exit 1
fi
ONE=${D%%,*}
P=work/pairs
O=results/real/offgrid
mkdir -p work "$P" "$O"
require_solver() {
    : "${SOLVER_ROOT:?Set the absolute path to tbg-ipt}"
    [[ "$SOLVER_ROOT" == /* && -f "$SOLVER_ROOT/src/sweep.py" ]]
    local rev
    rev=$(git -C "$SOLVER_ROOT" rev-parse HEAD)
    [[ "$rev" == ea4a28b4cfeaff84fa19352f3bb5585b1ad4229a ]] || { echo "Wrong tbg-ipt revision $rev" >&2; exit 1; }
}
