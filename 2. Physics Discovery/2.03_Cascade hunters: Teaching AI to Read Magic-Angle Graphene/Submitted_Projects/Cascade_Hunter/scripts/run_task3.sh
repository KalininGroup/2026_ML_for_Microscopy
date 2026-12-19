#!/usr/bin/env bash
# Task 3: real samples, blind (the measured twist angle is read only afterwards), and the IPT vs QMC solver bias.
# dI/dV channel, flat-band columns only (|nu| <= 3.9 under the authors' calibration), |bias| <= 60 mV.
# Every fit also gets: the CT-QMC reference (and the IPT twin of the QMC point when ../tbg-ipt/runs/qmc_twin
# exists) as extra candidates, the dip-at-E_F test on the 10 best cascades with its profile d(nu), and the
# attribution of the chi^2 gap to (nu, E) regions (explore.analyse). Then the robust signatures (task 1) in theory
# space and in data space, and the chemical potential of Zhang 2026 against the grid.
set -euo pipefail
WORKERS=${WORKERS:-8}
EXTRA="qmc"
[ -d ../tbg-ipt/runs/qmc_twin ] && EXTRA="qmc ../tbg-ipt/runs/qmc_twin"
X="--channel didv --workers $WORKERS --gap_top 10 --extra $EXTRA"
python -m cascade_hunters.hunt.task3 features --out explore/qmc_features.json
[ -f data_local/oh2021_deviceB/fig1f.npz ] || python scripts/fetch_oh_deviceB.py --out data_local/oh2021_deviceB
python -m cascade_hunters.hunt.explore wong2020 fig1c_low_res  --emax 60 $X --out explore/wong2020_fig1c_low_res
python -m cascade_hunters.hunt.explore wong2020 fig1c_high_res --emax 60 $X --out explore/wong2020_fig1c_high_res
python -m cascade_hunters.hunt.explore data_local/oh2021_deviceB fig1f $X --out explore/oh2021_deviceB_fig1f
python -m cascade_hunters.hunt.explore oh2021 fig1c $X --out explore/oh2021_fig1c
python -m cascade_hunters.hunt.explore oh2021 fig1d $X --out explore/oh2021_fig1d
python -m cascade_hunters.hunt.task3 signatures --source $( [ -d ../tbg-ipt/runs/qmc_twin ] && echo ../tbg-ipt/runs/qmc_twin ) --out explore/signatures.json
python -m cascade_hunters.hunt.task3 mu --out explore/zhang_mu.json
python -m cascade_hunters.hunt.task3 blind --n 8 --workers "$WORKERS" --out explore/qmc_blind.json
# Particle-hole test: hole side and electron side of Wong 2020 fitted separately (do they point to the same node?)
python -m cascade_hunters.hunt.explore wong2020 fig1c_low_res --emax 55 --nu_range -3.9 -0.1 $X --out explore/wong2020_fig1c_low_res_holes
python -m cascade_hunters.hunt.explore wong2020 fig1c_low_res --emax 55 --nu_range 0.1 3.9 $X --out explore/wong2020_fig1c_low_res_electrons
