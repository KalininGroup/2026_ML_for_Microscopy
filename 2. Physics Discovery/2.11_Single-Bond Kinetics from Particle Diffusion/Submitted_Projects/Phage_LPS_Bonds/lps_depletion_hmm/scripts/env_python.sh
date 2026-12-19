#!/usr/bin/env bash
# Resolve the Python interpreter of the project's conda environment, wherever conda lives.
#
#   source scripts/env_python.sh    # defines $ENV_PY
#   bash   scripts/env_python.sh    # prints the path
#
# Resolution order:
#   1. $PROJECT_PYTHON, if it points at an executable (explicit override)
#   2. the environment if it is already active ($CONDA_PREFIX)
#   3. `conda info --base`, then the usual install roots
#
# No `conda activate` is needed anywhere, and no path is hard-coded to one machine.

ENV_NAME="${CONDA_ENV_NAME:-hackathon-microscopia}"

_find_env_python() {
  local candidate base root

  if [[ -n "${PROJECT_PYTHON:-}" && -x "${PROJECT_PYTHON}" ]]; then
    printf '%s\n' "${PROJECT_PYTHON}"
    return 0
  fi

  if [[ "${CONDA_PREFIX:-}" == */"${ENV_NAME}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
    printf '%s\n' "${CONDA_PREFIX}/bin/python"
    return 0
  fi

  if base="$(conda info --base 2>/dev/null)"; then
    candidate="${base}/envs/${ENV_NAME}/bin/python"
    if [[ -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  fi

  for root in "${HOME}/miniforge3" "${HOME}/mambaforge" "${HOME}/miniconda3" \
              "${HOME}/anaconda3" /opt/conda /usr/share/miniconda; do
    candidate="${root}/envs/${ENV_NAME}/bin/python"
    if [[ -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done

  return 1
}

if ! ENV_PY="$(_find_env_python)"; then
  {
    echo "ERROR: could not find the conda environment '${ENV_NAME}'."
    echo "  Create it with:  conda env create -f environment.yml"
    echo "  Or point PROJECT_PYTHON at the interpreter you want to use."
  } >&2
  return 1 2>/dev/null || exit 1
fi

# Executed rather than sourced: print the path so it can be captured.
(return 0 2>/dev/null) || printf '%s\n' "${ENV_PY}"
