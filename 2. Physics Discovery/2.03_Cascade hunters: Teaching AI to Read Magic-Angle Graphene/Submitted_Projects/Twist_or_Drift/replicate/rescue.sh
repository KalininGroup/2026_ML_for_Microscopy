#!/usr/bin/env bash
# The material grid, neural training and quantitative evaluation are independent stages.
source "$(dirname "$0")/common.sh"
evaluate() {
    python -u risk/rescue_test.py --cube cube --hf2 cube_orbitals --new rescue_models --out rescue_stats --maps rescue_maps --models mix_networks --lock risk_stats/locked.json --device "$ONE" --stage "$1"
}
case "${1:-}" in
  grid)
    require_solver
    for stage in grid verify; do
        python -u interaction/offfield.py --solver "$SOLVER_ROOT" --out cube_orbitals --devices "$D" --stage "$stage"
    done
    ;;
  train)
    python -u risk/rescue_train.py --fields fields --thermal thermal_grid --out rescue_maps
    for key in mixed only; do
        python -u specificity/mixed_network.py --root "rescue_maps/$key" --out "rescue_models/$key" --stage launch --devices "${FIT_DEVICES:-$ONE}"
    done
    evaluate freeze
    ;;
  test)
    evaluate test
    python risk/rescue_stats.py rescue_stats --verify
    ;;
  local)
    require_solver
    python -u pathways/basin.py --solver "$SOLVER_ROOT" --grid bidir --fine direction_fine --out basin_grid --devices "$D"
    python pathways/basin_report.py basin_grid
    ;;
  *) echo 'Use grid, train, test or local.' >&2; exit 2 ;;
esac
