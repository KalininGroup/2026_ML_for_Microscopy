#!/usr/bin/env bash
# Prepare the isolated Python environment and the two external repositories.
#
# The two dependencies are pinned to the exact commits used for the published
# result, so a clean checkout reproduces the same physics.  Override with
# MLM3_CHALLENGES_REF / EDMORE_REF (or MLM3_CHALLENGES / EDMORE to reuse a
# local clone).
set -euo pipefail

SOLUTION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_DIR="$(cd "${SOLUTION_DIR}/.." && pwd)"
MLM3_URL="https://github.com/christophys/MLM3_Challenges.git"
EDMORE_URL="https://github.com/ben-mengz/EDMORE.git"
MLM3_CHALLENGES_REF="${MLM3_CHALLENGES_REF:-7043f1dde98d5efa0c4d75bc4a541c51acc56750}"
EDMORE_REF="${EDMORE_REF:-82263a15a1d7be477c970e7fa24680b154ec2aea}"

command -v uv >/dev/null 2>&1 || {
    echo "Se requiere uv: https://docs.astral.sh/uv/" >&2
    exit 1
}

# Clone a repository at a pinned commit.  An existing checkout is never
# modified: it is only reported, so the script cannot change the state of a
# repository the user is working on.
checkout_pinned() {
    local url="$1" dir="$2" ref="$3" marker="$4"
    if [[ -f "${dir}/${marker}" ]]; then
        local current
        current="$(git -C "${dir}" rev-parse HEAD 2>/dev/null || echo "desconocido")"
        if [[ "${current}" == "${ref}" ]]; then
            echo "  ${dir} -> ${current} (pin correcto)"
        else
            echo "  ${dir} ya existe en ${current}; el pin publicado es ${ref}." >&2
            echo "  No se modifica: para fijarlo, git -C ${dir} checkout ${ref}" >&2
        fi
        return 0
    fi
    rm -rf "${dir}"
    git init --quiet "${dir}"
    git -C "${dir}" remote add origin "${url}"
    if git -C "${dir}" fetch --quiet --depth 1 origin "${ref}" &&
        git -C "${dir}" checkout --quiet --detach FETCH_HEAD; then
        echo "  ${dir} -> ${ref}"
    else
        echo "AVISO: no se pudo fijar ${dir} en ${ref}; se usa la rama por defecto" >&2
        git -C "${dir}" fetch --quiet --depth 1 origin HEAD
        git -C "${dir}" checkout --quiet --detach FETCH_HEAD
    fi
}

if [[ -z "${MLM3_CHALLENGES:-}" ]]; then
    MLM3_CHALLENGES="${WORKSPACE_DIR}/MLM3_Challenges"
fi
echo "Harness oficial (MLM3_Challenges):"
checkout_pinned "${MLM3_URL}" "${MLM3_CHALLENGES}" "${MLM3_CHALLENGES_REF}" "mlm3/column_oracle/twin.py"

if [[ -z "${EDMORE:-}" ]]; then
    EDMORE="${WORKSPACE_DIR}/EDMORE"
fi
echo "EDMORE (fisica del twin):"
checkout_pinned "${EDMORE_URL}" "${EDMORE}" "${EDMORE_REF}" "vendor/emtwin/edmore_emtwin.py"

cd "${SOLUTION_DIR}"
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements-lock.txt

# shellcheck disable=SC1091
source activate.sh
python check_env.py

echo
echo "Entorno listo. Ejecuta el pipeline con:"
echo "  ./run_pipeline.sh L1 3"
