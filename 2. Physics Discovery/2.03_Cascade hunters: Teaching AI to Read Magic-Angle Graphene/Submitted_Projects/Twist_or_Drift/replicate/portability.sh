#!/usr/bin/env bash
# Requires the CPU, boundary, reference, thermal and orbital calculations of solver.sh.
source "$(dirname "$0")/common.sh"
here="$PWD/portability"
sup="$PWD/work/portable"
out="$PWD/work/projected"
temp="$PWD/work/projected-scratch"
mkdir -p "$sup"/{offgrid,boundary,orbitals,inputs} "$out" "$temp"
case "${1:-}" in
  prepare)
    for t in 101_60_80 103_60_80 103_70_80 105_60_80 105_60_85 107_50_80 107_60_80 109_60_80 109_80_80; do
        cp "offgrid/ipt_$t.npz" "$sup/offgrid/"
    done
    for i in 096 098 112 114; do
        cp "expand/th${i}_e06_r8/spectrum.npz" "$sup/boundary/ipt_${i}_60_80.npz"
    done
    mkdir -p "$sup/temperatures/th105_e06_r8_T116"
    cp thermal_reference/th105_e06_r8_T116/spectrum.npz "$sup/temperatures/th105_e06_r8_T116/"
    for field in HF HF2; do
        for pt in th105_e06 th100_e04 th100_e06 th102_e06 th102_e08 th108_e06 th108_e08 th110_e04 th110_e06; do
            name="${pt}_r8_${field}"
            dir=inputs
            if [[ "$pt" == th105_e06 ]]; then dir=orbitals; fi
            mkdir -p "$sup/$dir/${name}_T116"
            cp "fields/$name/spectrum.npz" "$sup/$dir/${name}_T116/"
        done
    done
    ;;
  measure)
    python -u "$here/run.py" real --src "$PWD/src" --support "$sup" --out "$out" --scratch "$temp" --device "$ONE" --sealed "$PWD/real_predictions.csv"
    python -u "$here/run.py" check --src "$PWD/src" --support "$sup" --out "$out" --scratch "$temp" --cpu-panels ''
    ;;
  controls)
    for i in 0 1 2 3; do
        python -u "$here/run.py" controls --src "$PWD/src" --support "$sup" --out "$out" --panel "$i" --device "$ONE"
        python -u "$here/k3.py" run --src "$PWD/src" --support "$sup" --inputs "$sup/inputs" --out "$out" --panel "$i" --device "$ONE"
    done
    ;;
  check)
    python -u "$here/exact_grid.py" --src "$PWD/src" --support "$sup" --reference "$out/real_label_free.json" --out "$out/double.json" --device "$ONE"
    ;;
  compare)
    printf '%s\n' '{"wong2020":1.06, "oh2021":1.13}' > "$temp/labels.json"
    python "$here/k3.py" summary --out "$out"
    python "$here/run.py" analyze --src "$PWD/src" --out "$out" --labels "$temp/labels.json"
    python "$here/report.py" "$out"
    ;;
  screening)
    for i in 0 1 2 3; do
        python -u "$here/screening.py" --src "$PWD/src" --support "$sup" --inputs "$PWD" --extension "$PWD/extension" --design third_stats/design.json --out screening --panel "$i" --device "$ONE"
    done
    python "$here/screen_stats.py" screening
    python "$here/screen_stats.py" screening --verify
    ;;
  *) echo 'Stages are prepare, measure, controls, check, compare and screening.' >&2; exit 2 ;;
esac
