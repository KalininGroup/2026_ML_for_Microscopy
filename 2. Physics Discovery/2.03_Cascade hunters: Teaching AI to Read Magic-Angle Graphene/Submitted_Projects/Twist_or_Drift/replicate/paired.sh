#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
stage=${1:-primary}
fields=(zoom bias33 gate33 both33)
case "$stage" in
  development|exploration)
    # Development explores nine fields. Only four enter the two planned comparisons.
    arms=(primary)
    extra=(bias33 gate33 both33)
    if [[ "$stage" == exploration ]]; then
      arms+=(common continuous curved noise)
      extra+=(anchors anchors_bias hybrid hybrid_anchors centre)
    fi
    for arm in "${arms[@]}"; do
        dev="$P/dev_$arm"
        if [[ "$arm" == primary ]]; then dev="$P/dev"; fi
        opts=(--devices "$D" --seed 2631711 --reps 2 --stress "$arm")
        python -u study/generate_profiles.py --kind zoom --out "$dev" "${opts[@]}"
        python -u study/acquisition.py --fields "${extra[@]}" --reference "$dev" --out "$P/fields_$arm" "${opts[@]}"
        python -u study/score_block.py "$dev" "$P/fields_$arm"/* --remove
    done
    if [[ "$stage" == exploration ]]; then python study/summarize_dev.py "$P"; fi
    ;;
  primary|common|continuous|curved|noise)
    N=6
    if [[ "$stage" == primary || "$stage" == common ]]; then N=12; fi
    mkdir -p "$P/evidence"
    for ((i=0;i<N;i++)); do
        python -u study/acquisition.py --seed 87038341 --stress "$stage" --out "$P/confirm/$stage" --fields "${fields[@]}" --devices "$D" --reps 1 --start "$i"
        python -u study/score_block.py "$P/confirm/$stage"/* --remove
    done
    python study/analyze_factorial.py --root "$P" --out "$P/evidence" --arms "$stage"
    ;;
  registration)
    python study/no_clipping.py --root "$P" --dest "$P/evidence/no_clipping.json"
    python study/check_registered.py --root "$P" --out "$P/check_align.json" --devices "$D"
    python study/registered_dev.py --root "$P" --out "$P/align_dev" --devices "$D"
    python study/registered_eval.py --root "$P" --dev "$P/align_dev" --out "$P/align" --devices "$D"
    python study/split_calibration.py --root "$P" --dev "$P/align_dev" --register "$P/align" --out "$P/split" --devices "$D"
    python study/low_fpr.py --kind grid --stage confirm --root "$P" --split "$P/split" --out "$P/ops"
    ;;
  devices)
    python study/check_device.py --features results/real/features.json --out "$P/evidence/check_device.json"
    python -u study/device_registration.py --features results/real/features.json --out "$P/devices" --devices "$D"
    ;;
  middle)
    for step in dev confirm; do
      python -u study/heldout.py --solutions interlaced --out heldout --stage "$step" --devices "$D"
      python -u study/heldout_stats.py --root heldout --out heldstats --stage "$step" --error interpolation/summary.json
      python -u study/heldout_split.py --solutions interlaced --root heldout --out heldsplit --stage "$step" --devices "$D"
      python -u study/low_fpr.py --kind middle --root heldout --split heldsplit --out heldops --stage "$step"
    done
    ;;
  *) echo "Unknown stage $stage" >&2; exit 2 ;;
esac
