#!/usr/bin/env bash
# The solver grid uses no experimental panels. Keep licensed data outside this project.
source "$(dirname "$0")/common.sh"
case "${1:-}" in
  models)
    require_solver
    python -u restricted_eval/cold_boundary.py --solver "$SOLVER_ROOT" --out cool_boundary --stage paired --devices "$D"
    python -u extension/verify_lattice.py --solver "$SOLVER_ROOT" --input cool_boundary --threads 1
    ;;
  compare)
    : "${XIAO_INPUTS:?Set XIAO_INPUTS to your authorised local data root, outside the project}"
    [[ "$XIAO_INPUTS" == /* && -d "$XIAO_INPUTS/experiment/xiao2026" ]]
    python restricted_eval/transfer_mu.py --input "$XIAO_INPUTS" --grid thermal_grid --outer expand --cold cool_boundary --out potential_aggregate/summary.json
    ;;
  *) echo 'Stages are models and compare' >&2; exit 2 ;;
esac
