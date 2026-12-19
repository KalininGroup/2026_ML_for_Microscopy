#!/usr/bin/env bash
# Reproduce every number and figure in this entry. CPU only, about 12 minutes.
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
cd "$(dirname "$0")"
test -f data/data/gpt_decision_trace_0.pkl || { echo "unpack the organisers' zip into data/ first"; exit 1; }
python3 -I src/01_build_and_diagnose.py        # features + localisation checks + diagnostics
python3 -I src/02_planted_truth.py             # control battery; exits non-zero if a control fires
python3 -I src/03_fit_real.py                  # preference function + held-out prediction
python3 -I src/06_history_null.py              # own vs foreign vs random history
python3 -I src/04_consistency.py               # WARP, agreement, rationalisable fraction
python3 -I src/07_within_run.py                # within-run predictability, content vs history
python3 -I src/05_figures.py                   # figures
echo "done: see results/ and figures/"
