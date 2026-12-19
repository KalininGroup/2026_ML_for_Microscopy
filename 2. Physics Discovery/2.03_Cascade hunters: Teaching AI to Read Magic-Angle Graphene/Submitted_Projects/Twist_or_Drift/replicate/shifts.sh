#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
arm=${1:-}
FIT=${FIT_DEVICES:-$ONE}
case "$arm" in
  train)
    python -u robust/worlds.py --stage train --root shifts
    python -u robust/fit_networks.py --root shifts --out models --devices "$FIT"
    ;;
  dev|test|physics)
    if [[ "$arm" == physics ]]; then
        python robust/novel.py --root shifts --solutions interlaced
    else
        python robust/worlds.py --root shifts --stage "$arm"
    fi
    for field in 0 3; do
        for model in physical plain randomized pca; do
            python -u robust/predict.py --root shifts --models models --stage "$arm" --out shiftpred --method "$model" --fov "$field" --device "$ONE" --devices "$D"
        done
        python -u robust/combine.py --root shifts --pred shiftpred --out estimates --stage "$arm" --fov "$field"
    done
    python -u robust/evaluate.py --root shifts --estimate estimates --out aggregate_shifts --stage "$arm"
    if [[ "$arm" == physics ]]; then
        python robust/novel_groups.py --root shifts --estimate estimates --out aggregate_shifts
    fi
    ;;
  controls)
    SHORTCUT_DEVICE="$ONE" python robust/shortcuts.py --root shifts --pred shiftpred --models models --out shortcuts
    ;;
  *) echo 'Use train, dev, test, physics or controls.' >&2; exit 2 ;;
esac
