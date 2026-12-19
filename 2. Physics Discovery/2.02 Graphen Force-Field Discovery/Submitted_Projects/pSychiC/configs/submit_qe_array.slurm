#!/bin/bash
#SBATCH --job-name=si_gr_qe
#SBATCH --partition=open
#SBATCH --nodes=1
#SBATCH --ntasks=16
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=1-26%6
#SBATCH --output=outputs/slurm_%A_%a.out
#SBATCH --error=outputs/slurm_%A_%a.err

set -euo pipefail

# Roar Collab software stack (confirmed via `module spider qe`)
# Note: if `module load qe/7.2-openmpi-4.1.1` says a prerequisite compiler/openmpi
# module is needed, run `module spider qe/7.2-openmpi-4.1.1` and add them above it.
module purge
module use /storage/icds/RISE/sw8/modules || true
module load qe/7.2-openmpi-4.1.1

cd "${SLURM_SUBMIT_DIR}"
mkdir -p outputs

JOB_NAME=$(sed -n "${SLURM_ARRAY_TASK_ID}p" manifest.txt | tr -d '\r')
IN_FILE="inputs/${JOB_NAME}.in"
OUT_FILE="outputs/${JOB_NAME}.out"

# Keep heavy wavefunction/scratch files on node-local $TMPDIR (never exhaust /storage/home quota!)
SCRATCH_ROOT="${TMPDIR:-/tmp}/${USER}_qe_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "${SCRATCH_ROOT}"
export ESPRESSO_TMPDIR="${SCRATCH_ROOT}"
export OMP_NUM_THREADS=1

# Replace tmp path on the fly inside a temporary copy so outdir points cleanly to $SCRATCH_ROOT
RUN_IN="${SCRATCH_ROOT}/${JOB_NAME}.in"
sed "s|outdir *=.*|outdir = '${SCRATCH_ROOT}'|" "${IN_FILE}" > "${RUN_IN}"
# Adjust pseudo_dir to absolute path in SLURM_SUBMIT_DIR
sed -i "s|pseudo_dir *=.*|pseudo_dir = '${SLURM_SUBMIT_DIR}/pseudos'|" "${RUN_IN}"

echo "Starting ${JOB_NAME} on $(hostname) with ${SLURM_NTASKS} MPI ranks at $(date)"
mpirun -np "${SLURM_NTASKS}" pw.x -nk 2 -in "${RUN_IN}" > "${OUT_FILE}"

rm -rf "${SCRATCH_ROOT}"
echo "Finished ${JOB_NAME} at $(date)"
