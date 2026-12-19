#!/usr/bin/env bash
# Second solution (v3c) from the tracks to the submission folder, on one computer.
#
#   pip install "numpy>=2" scipy pandas pyarrow numba joblib threadpoolctl tabulate     (Python >= 3.12)
#   P1_DATOS=/path/to/Phage_tracking_kinetics_hackaton/public  bash lps_depletion_hmm/v3c_submission/run_v3c.sh [work folder]
#
# The model is the LPS-depletion HMM as it was at commit 0431caa, with the two patches in parches/
# (N of the test movies from the v1 classifier, config/n_test.csv). The script extracts that commit
# into the work folder (default work/v3c/), patches it and runs it; ../src holds a later version
# that is not used here. The final answer is written to <work folder>/code/submission/.
#
# Every movie runs on one core; PROCS sets how many run at once (default: all cores). It is slower
# than v6, mostly because of the movies with N = 18, and it was not timed on a single computer.
# Resumable: the fits already done are skipped.
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
: "${P1_DATOS:?set P1_DATOS to the public/ folder of the dataset}"
mkdir -p "${1:-$ROOT/work/v3c}"
W=$(cd "${1:-$ROOT/work/v3c}" && pwd)
PY=$(command -v "${PYTHON:-python3}")
J=${PROCS:-$("$PY" -c 'import os; print(os.cpu_count())')}
"$PY" -c "import numpy, scipy, pandas, pyarrow, numba, joblib, tabulate; numpy.trapezoid" 2>/dev/null ||
  { echo "missing packages, or numpy < 2: see the pip line at the top of this script"; exit 1; }

if [ ! -d "$W/code" ]; then
  echo "extracting commit 0431caa into $W/code"
  mkdir -p "$W/code"
  git -C "$ROOT" archive 0431caa | tar -x -C "$W/code"
  (cd "$W/code" && patch -s -p1 < "$HERE/parches/run_fit.py.patch" && patch -s -p1 < "$HERE/parches/run_profiles.py.patch")
  cp "$HERE"/config/*.csv "$W/code/config/"
  cp "$HERE/combinar.py" "$HERE/control_n.py" "$W/code/scripts/"
fi
cd "$W/code"
export PROJECT_PYTHON="$PY" BONDKIN_DATA="$P1_DATOS" MPLBACKEND=Agg PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p results/tables results/logs
RUN="bash scripts/py"

echo "1/4  fit every movie, then its bonds"
$RUN scripts/run_fit.py --version v2 --free-delta --jobs "$J"
$RUN scripts/run_decode.py --version v2 --jobs "$J"
echo "2/4  LPS depletion profiles"
$RUN scripts/run_profiles.py --fit-version v2 --out-version v2c --drift --jobs "$J"
echo "3/4  constants of the model"
$RUN scripts/kdig_from_profiles.py --profiles v2c --base v2 --out v3 --temper 1.0
$RUN scripts/make_submission.py --version v3
echo "4/4  koff / kdig split of v1, submission and score on the examples"
$RUN scripts/combinar.py --base v3 --out v3c
$RUN scripts/make_submission.py --version v3c
$RUN scripts/score_examples.py --version v3c --in-sample partly --what "v3c"
echo "done: $W/code/submission"
