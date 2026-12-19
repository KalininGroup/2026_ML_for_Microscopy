#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
case "${1:-}" in
  forecast)
    mkdir -p chemical/locked holdout/blind
    python holdout/response.py --out chemical/locked
    python holdout/choi.py predict --out holdout/blind --devices "$D"
    ;;
  compare)
    : "${FULL_SOURCE:?Set FULL_SOURCE to the pinned data root containing the original device metadata}"
    test -f "$FULL_SOURCE/experiment/choi2021natphys/meta.json"
    test -f "$FULL_SOURCE/experiment/zhang2026/meta.json"
    CASCADE_HUNTERS_DATA="$FULL_SOURCE" python holdout/choi.py compare --out holdout/blind
    CASCADE_HUNTERS_DATA="$FULL_SOURCE" python holdout/compare_zhang.py --forecast chemical/locked/forecast.json --out chemical/reference.json
    ;;
  temperatures)
    require_solver
    python holdout/check_hartree.py --solver "$SOLVER_ROOT" --folder thermal_reference/th105_e06_r8_T116 --out chemical/check.json
    python holdout/paired_response.py --root thermal_grid --out chemical
    ;;
  correction)
    python holdout/corrected.py --out choi_calibration --original results/choi --fits results/transfer_model/deploy.json --devices "$D"
    python holdout/rebin.py --fits results/transfer_model/deploy.json --out rebin --devices "$D"
    ;;
  deployment)
    python -u holdout/dilation.py --fits results/transfer_model/deploy.json --rebin rebin --out device_transfer --devices "$D"
    python holdout/dilation_stats.py device_transfer --verify
    ;;
  *) echo 'Use forecast, compare, temperatures, correction or deployment.' >&2; exit 2 ;;
esac
