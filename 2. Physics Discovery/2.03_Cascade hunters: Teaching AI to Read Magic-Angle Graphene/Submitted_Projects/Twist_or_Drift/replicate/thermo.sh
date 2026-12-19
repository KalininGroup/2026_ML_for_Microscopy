#!/usr/bin/env bash
# Model calculations run without the experimental data. A separate local comparison
# is for users who already have permission to access the Yu et al. panels.
source "$(dirname "$0")/common.sh"
case "${1:-}" in
  solver)
    require_solver
    python -u restricted_eval/cold.py --solver "$SOLVER_ROOT" --out cold_grid --devices "$D" --stage pilot
    python -u restricted_eval/bounded.py --solver "$SOLVER_ROOT" --out cold_grid --devices "$D"
    python -u extension/verify_lattice.py --solver "$SOLVER_ROOT" --input cold_grid --threads 1
    mkdir -p thermo_test
    python restricted_eval/certify.py --root cold_grid --out thermo_test/certificates.json
    ;;
  forecast)
    : "${YU_INPUTS:?Set YU_INPUTS to your authorised local data root, outside this project}"
    [[ "$YU_INPUTS" == /* && -d "$YU_INPUTS/experiment/yu2022" ]]
    test -f thermo_test/certificates.json
    python restricted_eval/evaluate.py --source "$YU_INPUTS" --thermal thermal_grid --cold cold_grid --out thermo_test/forecast.json
    sha256sum thermo_test/forecast.json > thermo_test/forecast.sha256
    date -u --iso-8601=seconds > thermo_test/seal.utc
    ;;
  compare)
    : "${YU_INPUTS:?Set YU_INPUTS to your authorised local data root, outside this project}"
    sha256sum -c thermo_test/forecast.sha256
    python restricted_eval/compare.py --source "$YU_INPUTS" --forecast thermo_test/forecast.json --out thermo_test/comparison.json
    ;;
  *) echo 'Stages are solver, forecast and compare' >&2; exit 2 ;;
esac
