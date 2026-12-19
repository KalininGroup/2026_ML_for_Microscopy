#!/bin/bash
# ONE-TIME setup of GPAW on the cluster. Run it once, on the LOGIN node (it needs internet):
#   bash setup_env.sh
# It does nothing if GPAW already works. Otherwise it installs Miniforge (if there is no conda)
# and creates a conda environment "gpaw" in your home folder (no admin rights needed).
# After this, job.sh only activates the environment; the compute nodes install nothing.
set -eo pipefail
ENV_NAME=gpaw
FORGE="$HOME/miniforge3"

# 1) GPAW already there? (a module, or an environment someone made earlier)
if python3 -c "import gpaw" 2>/dev/null; then
    echo "GPAW is already importable here:"; gpaw info | head -20
    echo "Nothing to install. In job.sh, set the environment lines to whatever made it available."
    exit 0
fi

# 2) conda: use the cluster's, or install Miniforge in your home folder
if ! command -v conda >/dev/null 2>&1; then
    if [[ ! -x "$FORGE/bin/conda" ]]; then
        echo "No conda found: installing Miniforge in $FORGE"
        curl -fsSL -o /tmp/miniforge.sh \
            "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"
        bash /tmp/miniforge.sh -b -p "$FORGE"
        rm -f /tmp/miniforge.sh
    fi
    source "$FORGE/etc/profile.d/conda.sh"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi

# 3) the GPAW environment, built with its own MPI (OpenMPI) from conda-forge
if ! conda env list | grep -qE "^${ENV_NAME}[[:space:]]"; then
    conda create -y -n "$ENV_NAME" -c conda-forge "gpaw=*=*openmpi*" ase numpy scipy
fi
conda activate "$ENV_NAME"

# 4) PAW datasets (the pseudopotentials); downloaded once into your home folder
if ! gpaw info 2>/dev/null | grep -qi "PAW-datasets.*/"; then
    gpaw install-data "$HOME/gpaw-setups" --register
fi

# 5) check
gpaw info | head -30
mpiexec -n 2 gpaw python -c "from gpaw.mpi import world; print('MPI ok, rank', world.rank, 'of', world.size)"
echo
echo "Done. job.sh will use: conda activate $ENV_NAME"
