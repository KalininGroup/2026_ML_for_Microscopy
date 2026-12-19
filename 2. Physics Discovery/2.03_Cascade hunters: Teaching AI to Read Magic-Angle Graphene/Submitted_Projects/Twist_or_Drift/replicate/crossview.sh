#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
case "${1:-}" in
  surveys)
    python crossview/verify.py --out crosspred --devices "$D"
    python crossview/measure.py --mesh interlaced --boundary expand --out crosspred --devices "$D"
    python crossview/summary.py --root crosspred --real
    python crossview/energy.py --root crosspred --devices "$D"
    python crossview/draw.py --out crossmaps
    python crossview/controls.py --maps crossmaps --out crosspred --devices "$D"
    python crossview/summary.py --root crosspred
    ;;
  widths)
    python linewidth/common_width.py --out width --devices "$D"
    python linewidth/generate.py --out widthmaps
    python linewidth/observed.py --out width --reference final_boundary --devices "$D"
    python linewidth/controls.py --out width --maps widthmaps --devices "$D"
    ;;
  rank)
    # One parity comparison per geometry. A single physical card can handle all four, in sequence.
    IFS=, read -ra seq <<< "$D"
    p=()
    for i in 0 1 2 3; do p+=("${seq[i % ${#seq[@]}]}"); done
    four=$(IFS=,; echo "${p[*]}")
    python compatibility/parity.py --out rank/pilot.json --devices "$four"
    python compatibility/simulate_grid.py --cache fit_cache --pilot rank/pilot.json --out rank/scores --devices "$D" --measure
    python compatibility/simulate_grid.py --cache fit_cache --pilot rank/pilot.json --out rank/all --devices "$D"
    python compatibility/analyze.py --scores rank/all --root shifts --pred shiftpred --out rank
    ;;
  *) echo 'Use surveys, widths or rank.' >&2; exit 2 ;;
esac
