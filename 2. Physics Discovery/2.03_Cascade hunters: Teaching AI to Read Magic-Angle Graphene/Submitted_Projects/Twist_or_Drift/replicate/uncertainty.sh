#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
export DEVICES="$D"
dest=work/uncertainty
for f in ipt_105_55_08_operator ipt_105_60_08; do
    test -s "$O/$f.npz" || { echo 'Run bash replicate/solver.sh reference first.' >&2; exit 1; }
done
flags=()
backend="$D"
if [[ "${UNCERTAINTY_CPU:-0}" == 1 ]]; then
    flags+=(--cpu)
    backend=cpu
fi
for i in 0 1 2 3; do
    for mode in synth synth_qmcfix; do
        args=()
        if [[ "$mode" == synth ]]; then args+=(--legacy-qmc-order); fi
        python -u scripts/real_synth.py --panel "$i" --out "$dest/$mode" --offgrid "$O" "${flags[@]}" "${args[@]}"
    done
done
python -u scripts/real_table.py --devices "$backend" --calibration "$dest" --out "$dest/refit"
cmp real_predictions.csv "$dest/refit/real_predictions.csv"
python -u scripts/real_sensitivity.py "${flags[@]}"
