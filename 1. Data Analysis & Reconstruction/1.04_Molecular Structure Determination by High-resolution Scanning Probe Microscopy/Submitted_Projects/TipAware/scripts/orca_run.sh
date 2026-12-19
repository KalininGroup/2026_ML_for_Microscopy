#!/usr/bin/env bash
# Runs ORCA 6.1.1 (serial or parallel) on the compute server with the right environment and low priority.
# Usage: scripts/orca_run.sh <input.inp>      (number of processes set in the input: %pal nprocs N end)
# Output goes to <input>.out, in the input's folder.
#
# Why this wrapper is needed (diagnosed 2026-12-15):
#   ~/.openmpi/mca-params.conf sets mca_base_env_list with LD_LIBRARY_PATH=~/soft/openmpi/lib, but the
#   libraries are in lib64; mpirun imposes that value on child processes and they cannot find libmpi.so.40.
#   Here it is overridden with OMPI_MCA_mca_base_env_list, which takes precedence over that file.
# --bind-to none: by default mpirun pins processes to the first cores; with several ORCA jobs at once they would
#   all land on the same cores. Without pinning, the scheduler spreads them.
set -euo pipefail
ORCA_DIR="${ORCA_DIR:-$HOME/soft/orca}"
OMPI_DIR="${OMPI_DIR:-$HOME/soft/openmpi}"
inp="$(realpath "$1")"
export PATH="$OMPI_DIR/bin:$ORCA_DIR:$PATH"
export LD_LIBRARY_PATH="$OMPI_DIR/lib64:$ORCA_DIR:$ORCA_DIR/lib:${LD_LIBRARY_PATH:-}"
export OMPI_MCA_mca_base_env_list="LD_LIBRARY_PATH=$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # ORCA paraleliza por MPI, no por hilos
cd "$(dirname "$inp")"
exec nice -n 19 ionice -c3 "$ORCA_DIR/orca" "$(basename "$inp")" "--bind-to none" > "${inp%.inp}.out" 2>&1
