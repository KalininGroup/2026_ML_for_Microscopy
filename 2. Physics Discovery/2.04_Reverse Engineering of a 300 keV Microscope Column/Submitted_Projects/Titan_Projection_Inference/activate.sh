#!/usr/bin/env bash
# Activate the isolated environment and expose the official challenge harness.
# Usage: source activate.sh
set -euo pipefail

_SOLUTION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_WORKSPACE_DIR="$(cd "${_SOLUTION_DIR}/.." && pwd)"

if [[ ! -f "${_SOLUTION_DIR}/.venv/bin/activate" ]]; then
    echo "Falta .venv. Ejecuta primero: ./scripts/setup.sh" >&2
    return 1 2>/dev/null || exit 1
fi

# Locate the official MLM3 challenge harness.
_MLM3_ROOT=""
for _candidate in \
    "${MLM3_CHALLENGES:-}" \
    "${_WORKSPACE_DIR}/MLM3_Challenges" \
    "${_WORKSPACE_DIR}/mlm3_challenges"; do
    if [[ -n "${_candidate}" && -f "${_candidate}/mlm3/column_oracle/twin.py" ]]; then
        _MLM3_ROOT="$(cd "${_candidate}" && pwd)"
        break
    fi
done
if [[ -z "${_MLM3_ROOT}" ]]; then
    echo "No se encuentra MLM3_Challenges. Define MLM3_CHALLENGES o clónalo como repositorio hermano." >&2
    return 1 2>/dev/null || exit 1
fi

# Locate EDMORE, which provides emtwin and the TEM twin used by the harness.
_EDMORE_ROOT=""
for _candidate in \
    "${EDMORE:-}" \
    "${_WORKSPACE_DIR}/EDMORE" \
    "${_WORKSPACE_DIR}/edmore"; do
    if [[ -n "${_candidate}" && -f "${_candidate}/vendor/emtwin/edmore_emtwin.py" ]]; then
        _EDMORE_ROOT="$(cd "${_candidate}" && pwd)"
        break
    fi
done
if [[ -z "${_EDMORE_ROOT}" ]]; then
    echo "No se encuentra EDMORE. Define EDMORE o clónalo como repositorio hermano." >&2
    return 1 2>/dev/null || exit 1
fi

source "${_SOLUTION_DIR}/.venv/bin/activate"
export EDMORE="${_EDMORE_ROOT}"
export MLM3_CHALLENGES="${_MLM3_ROOT}"
export PYTHONPATH="${_MLM3_ROOT}:${_EDMORE_ROOT}/vendor/talos-twin:${_EDMORE_ROOT}/vendor/emtwin:${_SOLUTION_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
export NUMBA_CACHE_DIR="${_SOLUTION_DIR}/.cache/numba"
export MPLCONFIGDIR="${_SOLUTION_DIR}/.cache/matplotlib"
# The fit and the direct stage fan out over a process pool.  OpenBLAS would
# otherwise start one thread per core *inside* every worker (39 threads each
# on this machine), which oversubscribes the box by an order of magnitude and
# slows the runs down several times over.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export NUMBA_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE
mkdir -p "${NUMBA_CACHE_DIR}" "${MPLCONFIGDIR}"

echo "Entorno automatic_alignment activo: ${VIRTUAL_ENV}"
echo "MLM3_CHALLENGES=${MLM3_CHALLENGES}"
echo "EDMORE=${EDMORE}"
