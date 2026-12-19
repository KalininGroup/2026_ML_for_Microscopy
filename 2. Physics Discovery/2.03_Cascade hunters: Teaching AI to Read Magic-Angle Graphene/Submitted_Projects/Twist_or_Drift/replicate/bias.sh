#!/usr/bin/env bash
# Requires the CPU 1.05-degree control, 11.6 K library and orbital fields.
source "$(dirname "$0")/common.sh"
sim=(--ipt offgrid/ipt_105_60_80.npz --reference thermal_reference --fields fields --thermal thermal_grid)
runbias() {
    python -u holdout/bias_control.py "${sim[@]}" --devices "$D" --out bias_trial --stage "$1"
}
readout() {
    python holdout/bias_stats.py bias_trial --table real_predictions.csv --choi results/choi/locked.json --stage "$1"
}
case "${1:-}" in
  calibrate)
    runbias calibrate
    readout forecast
    readout compare
    ;;
  transfer)
    runbias check
    readout check
    python holdout/bias_stats.py bias_trial --table real_predictions.csv --choi results/choi/locked.json --verify
    ;;
  train)
    # First build the two original geometry ensembles with shifts.sh train.
    for j in 1 2; do
        python -u robust/panel_stage.py --stage data --root more_panels --fov "$j"
        python -u robust/panel_stage.py --stage train --root more_panels --out more_networks --devices "${FIT_DEVICES:-$ONE}" --fov "$j"
    done
    python robust/panel_stage.py --stage freeze --old models --out more_networks --record panel_scores
    ;;
  compare)
    python -u robust/panel_eval.py --old models --out more_networks --record panel_scores --cube cube --hf2 cube_orbitals --bias bias_trial "${sim[@]}" --device "$ONE"
    python robust/panel_stats.py panel_scores bias_trial
    python robust/panel_stats.py panel_scores bias_trial --verify
    ;;
  *) echo 'Use calibrate, transfer, train, or compare.' >&2; exit 2 ;;
esac
