#!/usr/bin/env bash
# Full reproduction from the official data. Needs CASCADE_HUNTERS_DATA (or network access for the HF download).
# Stages: baseline -> simulations -> physics fits -> predictions + validation -> learned comparator -> metrics, figures, tests.
# Wall time ~15 min on 6 cores. Usage: bash run_all.sh [stage ...]   (stages: baseline sims fits predict learned report)
set -euo pipefail
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONHASHSEED=0
PY=${PYTHON:-python}
STAGES=${*:-baseline sims fits predict learned report}
mkdir -p results work/fits
for s in $STAGES; do case $s in
baseline)
  $PY scripts/run_baseline.py --split dev  --out results/baseline_dev.csv
  $PY scripts/run_baseline.py --split test --out results/baseline_test.csv ;;
sims)
  $PY scripts/make_sims.py --seed 7001 --per 8  --out work/sims/tune
  $PY scripts/make_sims.py --seed 9001 --per 20 --out work/sims/hold
  $PY scripts/make_sims.py --seed 11001 --per 6 --levels medium,hard --stress scale1.5        --out work/sims/stress_scale1.5
  $PY scripts/make_sims.py --seed 12001 --per 6 --levels medium,hard --stress random-families --out work/sims/stress_random-families
  $PY scripts/make_sims.py --seed 13001 --per 6 --levels medium,hard --stress wide-jitter     --out work/sims/stress_wide-jitter
  for n in tune hold stress_scale1.5 stress_random-families stress_wide-jitter; do
    $PY scripts/run_baseline.py --sims work/sims/$n --out work/fits/baseline_${n#stress_}.csv; done
  for n in scale1.5 random-families wide-jitter; do mv work/fits/baseline_$n.csv work/fits/baseline_stress_$n.csv; done ;;
fits)
  $PY scripts/fit_split.py --split dev  --out work/fits/final_dev.json
  $PY scripts/fit_split.py --split test --out work/fits/final_test.json
  $PY scripts/fit_split.py --sims work/sims/tune --out work/fits/v1_tune.json
  $PY scripts/fit_split.py --sims work/sims/hold --out work/fits/v1_hold.json
  for n in scale1.5 random-families wide-jitter; do
    $PY scripts/fit_split.py --sims work/sims/stress_$n --out work/fits/v1_stress_$n.json; done
  for ab in no-gate no-shift no-background; do
    $PY scripts/fit_split.py --sims work/sims/hold --ablation $ab --out work/fits/abl_${ab}_hold.json; done
  $PY scripts/fit_split.py --sims work/sims/hold --prior-level hard --out work/fits/abl_prior-hard_hold.json ;;
predict)
  $PY scripts/predict.py --fits work/fits/final_dev.json  --split dev  --out results/dev_predictions.csv --summary results/dev_posterior_summary.json
  $PY scripts/predict.py --fits work/fits/final_test.json --split test --out results/predictions.csv     --summary results/test_posterior_summary.json
  $PY scripts/validate_submission.py results/predictions.csv --split test
  $PY scripts/validate_submission.py results/dev_predictions.csv --split dev
  $PY -m cascade_hunters.score results/dev_predictions.csv ;;
learned)
  $PY scripts/learned.py --per-cascade 100 --out work/learned_n100 ;;
report)
  $PY scripts/report_metrics.py --out results/metrics.json
  $PY scripts/figures.py --out results/figures
  $PY -m pytest -q ;;
*) echo "unknown stage $s"; exit 1 ;;
esac; done
