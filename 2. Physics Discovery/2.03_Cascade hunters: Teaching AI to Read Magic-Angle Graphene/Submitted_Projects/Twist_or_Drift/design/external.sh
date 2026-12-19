#!/usr/bin/env bash
# Four new regimes specified in EXTERNAL.md. Writes only under the supplied work directory.
set -euo pipefail
: "${SOLVER_ROOT:?Set the local tbg-ipt path}"
: "${EXTENSION_OUT:?Select the output directory}"
: "${IPT_NPROC:=2}"
here="$(cd "$(dirname "$0")" && pwd)"
python -u "$here/sweep_extension.py" --solver "$SOLVER_ROOT" --out "$EXTENSION_OUT/ratio85" --threads "$IPT_NPROC" --angles 1.05 --ratio .85 --eps 6
python -u "$here/sweep_extension.py" --solver "$SOLVER_ROOT" --out "$EXTENSION_OUT/eps7" --threads "$IPT_NPROC" --angles 1.03 --eps 7
python -u "$here/sweep_extension.py" --solver "$SOLVER_ROOT" --out "$EXTENSION_OUT/eps5" --threads "$IPT_NPROC" --angles 1.07 --eps 5
python -u "$here/sweep_extension.py" --solver "$SOLVER_ROOT" --out "$EXTENSION_OUT/eps8" --threads "$IPT_NPROC" --angles 1.09 --eps 8
