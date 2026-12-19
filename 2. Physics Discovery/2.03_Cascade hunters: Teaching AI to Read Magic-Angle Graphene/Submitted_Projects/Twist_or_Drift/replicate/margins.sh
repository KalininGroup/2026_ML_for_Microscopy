#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
case "${1:-}" in
  frozen)
    mkdir -p work/boundary
    for i in 096 098 112 114; do
        cp "expand/th${i}_e06_r8/spectrum.npz" "work/boundary/ipt_${i}_60_80.npz"
    done
    bash margins/rebuild.sh "$PWD/offgrid" "$PWD/work/boundary" "$PWD/work/margins"
    ;;
  windows)
    python study/margin_fit.py --cube cube --quarter quarter --out angle_warning --devices "$D"
    python study/margin_stats.py angle_warning
    python study/trust.py angle_warning "$P/transfer/tiles"
    ;;
  *) echo 'Stages are frozen and windows' >&2; exit 2 ;;
esac
