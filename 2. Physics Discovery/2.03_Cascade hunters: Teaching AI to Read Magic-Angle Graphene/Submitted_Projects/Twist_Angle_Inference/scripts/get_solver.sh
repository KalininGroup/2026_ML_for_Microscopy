#!/usr/bin/env bash
# Fetch the theory solver at a pinned commit. Needed only for task 3 / the stretch goal.
#
# tbg-ipt is NOT a pip-installable package: its pyproject has no [build-system] and no packages
# table, and it is run as `python src/dmft_ipt.py`. So we pin a clone rather than declare a
# dependency, and record the commit here so a reviewer can reproduce the exact solver we used.
set -euo pipefail
cd "$(dirname "$0")/.."

SOLVER_COMMIT=ea4a28b4cfeaff84fa19352f3bb5585b1ad4229a    # "README: numpy 2 works", 2026-12-14

mkdir -p vendor
if [ ! -d vendor/tbg-ipt/.git ]; then
  git clone https://github.com/omniscale-ai/tbg-ipt.git vendor/tbg-ipt
fi
git -C vendor/tbg-ipt fetch --quiet origin
git -C vendor/tbg-ipt checkout --quiet "$SOLVER_COMMIT"
echo "tbg-ipt pinned at $(git -C vendor/tbg-ipt rev-parse --short HEAD)"

VIRTUAL_ENV="$PWD/.venv" uv pip install -q numba    # the only dep the kit does not already have

cat <<'USAGE'

usage (from the repo root):
  IPT_NPROC=8 ./.venv/bin/python vendor/tbg-ipt/src/dmft_ipt.py 0.4 --out runs/nu04.npz
  IPT_NPROC=8 ./.venv/bin/python vendor/tbg-ipt/src/sweep.py --start 0 --stop 3.8 --step 0.1 --dir runs/sweep_pos
first run compiles the numba kernel (~30 s); ~15-25 s per filling point after that,
so a full cascade is ~20 min on 12 cores and ~30 min on 8.
USAGE
