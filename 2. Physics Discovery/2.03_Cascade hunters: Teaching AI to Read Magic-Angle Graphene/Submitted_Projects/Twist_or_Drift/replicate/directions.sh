#!/usr/bin/env bash
# Requires the paired 11.6 K reference curves from solver.sh thermal.
source "$(dirname "$0")/common.sh"
require_solver
check_grid() {
    python -u extension/verify_lattice.py --solver "$SOLVER_ROOT" --input "$1" --threads 1
}
both_ways() {
    python -u pathways/solve.py --solver "$SOLVER_ROOT" --out bidir --devices "$D" --stage "$1"
}
compare_paths() {
    python -u pathways/comparison.py --grid bidir --thermal thermal_grid --out direction_stats --devices "$D" "$@"
}
case "${1:-}" in
  reference)
    both_ways pilot
    check_grid bidir
    compare_paths --pilot
    ;;
  restarts)
    python -u pathways/restart.py --grid bidir --out direction_restarts --solver "$SOLVER_ROOT" --devices "$D"
    python -u pathways/restart.py --grid bidir --out direction_fine --solver "$SOLVER_ROOT" --devices "$D" --finer
    python pathways/curves.py
    ;;
  fresh)
    python -u pathways/finepaths.py --solver "$SOLVER_ROOT" --out fine_grid --devices "$D"
    check_grid fine_grid
    python -u pathways/finepaths.py --solver "$SOLVER_ROOT" --out fine_grid --devices "$D" --compare direction_fine
    ;;
  catalogue)
    both_ways control
    both_ways grid
    check_grid bidir
    compare_paths
    python pathways/summarize.py direction_stats --verify
    ;;
  paired)
    python -u pathways/paired_fine.py --solver "$SOLVER_ROOT" --grid bidir --source direction_stats --out paired_fine --devices "$D"
    python pathways/paired_stats.py paired_fine
    python pathways/paired_stats.py paired_fine --verify
    ;;
  orbitals)
    python -u pathways/field_paths.py --solver "$SOLVER_ROOT" --devices "$D"
    python -u pathways/field_paths.py --solver "$SOLVER_ROOT" --devices "$D" --verify
    python -u pathways/field_contrast.py --stage anchored
    python -u pathways/field_contrast.py --stage paths
    ;;
  *) echo 'Stages are reference, restarts, fresh, catalogue, paired and orbitals' >&2; exit 2 ;;
esac
