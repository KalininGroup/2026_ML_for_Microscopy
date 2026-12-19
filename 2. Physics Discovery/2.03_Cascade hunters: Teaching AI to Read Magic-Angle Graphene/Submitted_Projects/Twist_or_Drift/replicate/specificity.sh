#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
# Limit simultaneous training workers independently of the profiling devices.
FIT=${FIT_DEVICES:-$ONE}
case "${1:-}" in
  train)
    for step in train dev; do
        python -u specificity/materials.py --grid interlaced --out origin_maps --stage "$step"
    done
    python -u specificity/physical.py --root origin_maps --out origin_fits --stage dev --devices "$D" --check
    python -u specificity/physical.py --root origin_maps --out origin_fits --stage dev --devices "$D"
    python -u specificity/network.py --root origin_maps --out origin_probe --device "$ONE" --check
    python -u specificity/learn.py --root origin_maps --out origin_models --devices "$FIT"
    python -u specificity/predict.py --root origin_maps --models origin_models --out origin_logits --device "$ONE" --stage dev
    python -u specificity/assess.py --root origin_maps --fits origin_fits --pred origin_logits --out origin_stats --stage dev
    python specificity/stats_origin.py origin_stats/dev --verify
    ;;
  test)
    python -u specificity/materials.py --grid cube --out origin_maps --stage test --lock origin_stats/locked.json
    python -u specificity/physical.py --root origin_maps --out origin_fits --stage test --devices "$D"
    python -u specificity/predict.py --root origin_maps --models origin_models --out origin_logits --device "$ONE" --stage test --lock origin_stats/locked.json
    python -u specificity/assess.py --root origin_maps --fits origin_fits --pred origin_logits --out origin_stats --stage test
    python specificity/stats_origin.py origin_stats/test --verify
    ;;
  alternative-dev|alternative-test)
    st=${1#alternative-}
    if [[ "$st" == dev ]]; then
        python -u specificity/train_profiles.py --root origin_maps --out origin_trainfits --devices "$D" --check
        python -u specificity/train_profiles.py --root origin_maps --out origin_trainfits --devices "$D"
    fi
    python -u specificity/controls.py --root origin_maps --fits origin_fits --train origin_trainfits --out origin_controls --stage "$st"
    ;;
  mixed-dev|mixed-test)
    st=${1#mixed-}
    policy=()
    if [[ "$st" == dev ]]; then
        python -u specificity/combinations.py --grid interlaced --out mix_maps --stage train
        python -u specificity/combinations.py --grid interlaced --out mix_maps --stage dev
        python -u specificity/mixed_network.py --root mix_maps --out mix_probe --stage check --device "$ONE"
        python -u specificity/mixed_network.py --root mix_maps --out mix_networks --stage launch --devices "$FIT"
        python -u specificity/mixed_physics.py --root mix_maps --out mix_fits --stage dev --devices "$D" --check
    else
        policy=(--lock mix_stats/locked.json)
        python -u specificity/combinations.py --grid cube --out mix_maps --stage test "${policy[@]}"
    fi
    python -u specificity/mixed_physics.py --root mix_maps --out mix_fits --stage "$st" --devices "$D"
    python -u specificity/mixed_network.py --root mix_maps --out mix_networks --single origin_models --single-lock origin_stats/locked.json --stage "$st" --device "$ONE" "${policy[@]}"
    python -u specificity/mixed_scores.py --root mix_maps --nets mix_networks --fits mix_fits --out mix_stats --stage "$st"
    python specificity/stats_mixed.py "mix_stats/$st" --verify
    if [[ "$st" == test ]]; then
        python specificity/support_check.py --single origin_stats/test --mixed mix_stats/test --output common_sets.json
    fi
    ;;
  risk)
    python risk/calibrate.py --stats mix_stats --out risk_stats/locked.json
    python -u risk/measure.py --models mix_networks --lock risk_stats/locked.json --grid quarter --out risk_stats/test --device "$ONE" --check mix_maps/test --table mix_stats/test/estimates.csv.gz
    python -u risk/measure.py --models mix_networks --lock risk_stats/locked.json --grid quarter --out risk_stats/test --device "$ONE"
    python risk/stats.py risk_stats/test risk_stats/locked.json --verify
    python risk/support.py risk_stats
    ;;
  repeat)
    python risk/repeat_cut.py risk_stats repeat_decisions/locked.json
    python -u risk/repeat.py --models mix_networks --lock repeat_decisions/locked.json --grid quarter --out repeat_decisions/test --device "$ONE"
    python risk/repeat_stats.py repeat_decisions/test
    python risk/repeat_stats.py repeat_decisions/test --verify
    ;;
  domains)
    python -u risk/domains.py --grid fields --thermal thermal_grid --out domain_stats --models mix_networks --lock risk_stats/locked.json --device "$ONE"
    python risk/domain_stats.py domain_stats risk_stats/locked.json --verify
    ;;
  *) echo 'Use train, alternative-dev, mixed-dev, test, alternative-test, mixed-test, risk, repeat or domains.' >&2; exit 2 ;;
esac
