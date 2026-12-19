#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
case "${1:-}" in
  landmarks)
    python scripts/optics_stamp.py --verify
    python scripts/optics_selftest.py
    python -u scripts/optics_inject.py
    python -u scripts/optics_run.py
    python -u scripts/optics_figure.py
    ;;
  shape)
    python -u optical/shapes.py --out shape_fit --device "${SHAPE_DEVICE:-$ONE}"
    python -u optical/anchors.py shape_fit
    ;;
  *) echo 'Use landmarks or shape.' >&2; exit 2 ;;
esac
