#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
case "${1:-}" in
  grid)
    require_solver
    for stage in grid verify; do
        python -u interaction/third.py --solver "$SOLVER_ROOT" --out third_fields --devices "$D" --stage "$stage"
    done
    ;;
  test)
    python risk/unseen_stats.py rescue_stats rescue_stats/locked.json --old
    python -u risk/unseen.py --cube cube --hf2 cube_orbitals --hf third_fields --new rescue_models --out third_stats --models mix_networks --lock rescue_stats/locked.json --device "$ONE"
    python risk/unseen_stats.py third_stats rescue_stats/locked.json --verify
    ;;
  train)
    python -u risk/routing.py --stage train --train rescue_maps/mixed/train --out selector --device "$ONE"
    ;;
  route)
    python -u risk/routing.py --stage predict --cube cube --hf2 cube_orbitals --hf third_fields --lock rescue_stats/locked.json --results third_stats --out selector --device "$ONE"
    python risk/routing_stats.py selector third_stats --verify
    ;;
  paths)
    python -u risk/path_effect.py --grid bidir --thermal thermal_grid --source direction_stats --new rescue_models --out path_effect --models mix_networks --lock rescue_stats/locked.json --cuts risk_stats/locked.json --device "$ONE"
    python risk/path_effect_stats.py path_effect --verify
    ;;
  triad)
    python -u risk/triad_data.py --fields fields --thermal thermal_grid --old rescue_maps --out triad_data
    mkdir -p triad_models
    python -u specificity/mixed_network.py --root triad_data --out triad_models --stage train --device "$ONE" --parts 1 --index 0
    for stage in freeze test; do
        python -u risk/triad.py --cube cube --hf2 cube_orbitals --hf third_fields --new rescue_models --out triad_stats --models mix_networks --lock rescue_stats/locked.json --triad triad_models --maps triad_data --last third_stats --device "$ONE" --stage "$stage"
    done
    python risk/triad_stats.py triad_stats --verify
    ;;
  specialists)
    python -u risk/specialists.py --train triad_data/train --out specialists --device "$ONE"
    python -u risk/choose.py --cube cube --hf2 cube_orbitals --hf third_fields --new rescue_models --out specialists --models mix_networks --lock rescue_stats/locked.json --triad triad_models --last triad_stats --device "$ONE"
    python risk/choose.py --out specialists --collect
    python risk/choose_stats.py specialists --verify
    ;;
  binary)
    python -u risk/binary.py --cube cube --hf2 cube_orbitals --hf third_fields --new rescue_models --out binary --router specialists --models mix_networks --lock rescue_stats/locked.json --triad triad_models --last triad_stats --device "$ONE"
    python risk/binary.py --out binary --collect
    python risk/binary_stats.py binary --verify
    ;;
  noisy)
    python risk/noise_cut.py binary noisy/locked.json
    for noise in normal high; do
        python -u risk/noise_test.py --cube cube --hf2 cube_orbitals --hf third_fields --new rescue_models --out noisy --noise "$noise" --router specialists --models mix_networks --lock rescue_stats/locked.json --triad triad_models --last triad_stats --device "$ONE"
        python risk/noise_test.py --out noisy --noise "$noise" --collect
    done
    python risk/noise_stats.py noisy
    python risk/noise_stats.py noisy --verify
    ;;
  limit)
    python limit/policy.py binary work/derived_policy --dev noisy/summary.json
    for noise in normal high; do
        python -u risk/limit_test.py --cube cube --hf2 cube_orbitals --hf third_fields --new rescue_models --out limit_test --noise "$noise" --router specialists --models mix_networks --lock rescue_stats/locked.json --triad triad_models --last triad_stats --device "$ONE"
        python risk/limit_test.py --out limit_test --noise "$noise" --collect
    done
    python risk/limit_stats.py limit_test work/derived_policy noisy/locked.json
    python risk/limit_stats.py limit_test work/derived_policy noisy/locked.json --verify
    ;;
  mixpath)
    opts=(--grid bidir --thermal thermal_grid --source direction_stats --lock rescue_stats/locked.json --cuts risk_stats/locked.json)
    for k in 0 1; do
        python -u risk/path_train.py "${opts[@]}" --out path_maps --part "$k"
    done
    python risk/path_train.py --out path_maps --finalize
    for bank in reference adapted; do
        python -u specificity/mixed_network.py --root "path_maps/$bank" --out "path_models/$bank" --stage train --device "$ONE" --parts 1 --index 0
    done
    for stage in freeze test; do
        python -u risk/path_test.py "${opts[@]}" --maps path_maps --new path_models --out path_solution --device "$ONE" --stage "$stage"
    done
    python risk/path_stats.py path_solution --verify
    ;;
  *) echo 'Stages are grid, train, test, route, paths, triad, specialists, binary, noisy, limit and mixpath' >&2; exit 2 ;;
esac
