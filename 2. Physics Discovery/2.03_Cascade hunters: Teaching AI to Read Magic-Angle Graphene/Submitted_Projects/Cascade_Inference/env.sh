# Source from the repository root before running uv or Jupyter.
export CASCADE_REVISION=1f0c22f34ede1c57dea3ca6ab28fa1e456cfeefc
export CASCADE_HUNTERS_DATA="$PWD/data/$CASCADE_REVISION"
export UV_CACHE_DIR="$PWD/.cache/uv"
export HF_HOME="$PWD/.cache/huggingface"
export JUPYTER_DATA_DIR="$PWD/.cache/jupyter/data"
export JUPYTER_CONFIG_DIR="$PWD/.cache/jupyter/config"
export IPYTHONDIR="$PWD/.cache/ipython"
export MPLCONFIGDIR="$PWD/.cache/matplotlib"
# Keep nested numerical libraries from multiplying parallel jobs.
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
