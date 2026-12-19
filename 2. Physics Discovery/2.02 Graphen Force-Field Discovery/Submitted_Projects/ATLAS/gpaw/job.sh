#!/bin/bash
# One GPAW job on one CPU node of the cluster (partition "normal": 24 cores, 128 GB).
#
# Submit from inside this folder:
#   sbatch --job-name=relax_SiC3   job.sh relax.py SiC3
#   sbatch --job-name=rattle_SiC3  job.sh rattle.py SiC3
# or let submit_all.sh do it for every structure.
#
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=24
#SBATCH --cpus-per-task=1
#SBATCH --mem=100G
#SBATCH --time=48:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -eo pipefail
cd "$SLURM_SUBMIT_DIR"

# ---- environment: made once by setup_env.sh (run it on the login node first) ----
# Uses the conda env "gpaw" if it exists; otherwise whatever is already on the PATH
# (e.g. a cluster module: add "module load gpaw" here if the cluster has one).
if [[ -f "$HOME/miniforge3/etc/profile.d/conda.sh" ]]; then
    source "$HOME/miniforge3/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi
if command -v conda >/dev/null 2>&1 && conda env list | grep -qE '^gpaw[[:space:]]'; then
    conda activate gpaw
fi
if ! python -c "import gpaw" 2>/dev/null; then
    echo "GPAW not found on this node. Run 'bash setup_env.sh' once on the login node, then resubmit." >&2
    exit 1
fi
# ---------------------------------------------------------------------------

# One thread per MPI process, otherwise the maths libraries fight over the cores
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ulimit -s unlimited || true

python "$@" --dry-run                       # fail in seconds, not hours, if something is wrong
mpiexec -n "$SLURM_NTASKS" gpaw python -- "$@"
