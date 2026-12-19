#!/usr/bin/env bash
# The IPT twin of the CT-QMC reference (stretch goal / task 3 solver bias): tbg-ipt at its default parameters
# (theta = 1.05 deg, w0/w1 = 0.8, xi = 10 nm, eps = 6: the THF set of arXiv:2509.18256, App. I), Lorenzo Crippa's
# mean field (IPT_TERMS=lmf), T = 11.6 K, nu = 0..4 step 0.1: the model and temperature of theory/qmc/cascade_plot_2
# at its assumed point (the dataset does not state theta, eps or w0/w1), so only the solver differs. ~20 min on 12 threads.
#   TBG_IPT=/path/to/tbg-ipt bash scripts/run_twin.sh
set -euo pipefail
TBG_IPT=${TBG_IPT:-../tbg-ipt}
OUT=$(cd "$TBG_IPT" && pwd)/runs/qmc_twin
( cd "$TBG_IPT" && IPT_NPROC=${IPT_NPROC:-12} IPT_TERMS=lmf python src/sweep.py --start 0 --stop 4.0 --step 0.1 \
    --T 11.6 --dir runs/qmc_twin --maxit 200 && python src/fill.py runs/qmc_twin )
python -m cascade_hunters.hunt.task3 compare --source "$OUT" --out explore/qmc_twin_compare.json
python -m cascade_hunters.hunt.task3 blind --source "$OUT" --n 8 --workers "${WORKERS:-8}" --out explore/qmc_twin_blind.json
