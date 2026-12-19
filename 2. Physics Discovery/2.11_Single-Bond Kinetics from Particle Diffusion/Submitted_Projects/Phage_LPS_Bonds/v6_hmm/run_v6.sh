#!/usr/bin/env bash
# Main solution (v6) from the tracks to the submission folder, on one computer.
#
#   pip install -r v6_hmm/requirements.txt
#   P1_DATOS=/path/to/Phage_tracking_kinetics_hackaton/public  bash v6_hmm/run_v6.sh [output folder]
#
# Output (default work/v6/): fits/ (one fit per movie), results/ (tables and scores) and submission/
# (params_data.csv, params_test.csv and bonds/<movie_id>.csv, the format the organisers ask for).
#
# It starts, like the submitted run, from the v5 estimates in v5_hmm/resultados/ and from the v1
# features in v1_hmm/resultados/; both are in the repository.
#
# Cost: about 14 CPU hours for the 156 movies: roughly 2 h on 8 cores, 1 h on 16. The slowest movie
# alone takes about 30 min. Every movie runs on one core; PROCS sets how many run at once (default:
# all cores). Resumable: run it again and it skips the movies already fitted.
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$ROOT"
: "${P1_DATOS:?set P1_DATOS to the public/ folder of the dataset}"
export P1_DATOS
OUT=${1:-work/v6}
PY=${PYTHON:-python3}
PROCS=${PROCS:-$("$PY" -c 'import os; print(os.cpu_count())')}
"$PY" -c "import numpy, scipy, pandas, pyarrow, sklearn, numba; numpy.trapezoid" 2>/dev/null ||
  { echo "missing packages, or numpy < 2: pip install -r v6_hmm/requirements.txt"; exit 1; }
mkdir -p "$OUT/results"

echo "1/4  the six example movies, and their score"
"$PY" -I v6_hmm/correr_v6.py examples_bonds examples_kinetics --het --escalas-d 9 --procs "$PROCS" --salida "$OUT/fits"
"$PY" -I v6_hmm/evaluar_ejemplos.py "$OUT/fits"

echo "2/4  the 150 movies of data/ and test/"
"$PY" -I v6_hmm/correr_v6.py data test --het --escalas-d 9 --procs "$PROCS" --salida "$OUT/fits"

echo "3/4  probability of each condition for the test movies"
"$PY" -I v6_hmm/clasificar_v6.py --salida "$OUT/results"

echo "4/4  koff / kdig split, checks and submission"
"$PY" -I v6_hmm/armar_v6.py --v6 "$OUT/fits" --clas "$OUT/results" --resultados "$OUT/results" --entrega "$OUT/submission"
echo "done: $OUT/submission"
