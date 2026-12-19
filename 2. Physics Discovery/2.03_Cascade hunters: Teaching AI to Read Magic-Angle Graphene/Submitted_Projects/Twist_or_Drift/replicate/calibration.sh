#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
export TRANSFER_IPT="${TRANSFER_IPT:-$PWD/thermal_reference}"
export TRANSFER_CACHE="$PWD/work/transfer_cache" DEVICES="$D"
test -f "$TRANSFER_IPT/th105_e06_r8_T116/convergence.csv"
opt=()
if [[ "${CALIBRATION_CPU:-0}" == 1 ]]; then opt+=(--cpu); fi
dst=results/transfer_model
mkdir -p "$TRANSFER_CACHE" "$dst"
case "${1:-}" in
  selftest)
    python scripts/transfer_selftest.py ;;
  spectral)
    python -u scripts/transfer_run.py
    python -u scripts/transfer_run.py --kappa 0.5 --out "$dst/confirm_kappa0.5.json"
    python -u scripts/transfer_run.py --kappa 2 --out "$dst/confirm_kappa2.json"
    python scripts/transfer_third.py
    ;;
  simulations)
    for fov in 0 3; do
        python -u scripts/transfer_layerC.py --fov "$fov" --arm registered "${opt[@]}"
        for arm in r1 r0 r03; do
            python -u scripts/transfer_layerC.py --fov "$fov" --arm "$arm" --libraries original,C1@46.4,C3@46.4,C3@11.6 "${opt[@]}"
        done
    done
    ;;
  devices)
    python -u scripts/transfer_layerD.py --arm registered "${opt[@]}"
    for arm in r0 r03; do
        python -u scripts/transfer_layerD.py --arm "$arm" --libraries original,C1@11.6,C3@11.6 "${opt[@]}"
    done
    ;;
  report)
    python scripts/transfer_width.py
    python scripts/transfer_report.py
    ;;
  *) echo 'Use selftest, spectral, simulations, devices or report.' >&2; exit 2 ;;
esac
