#!/usr/bin/env bash
# After solver.sh thermal, interaction and orbitals, in a scratch experiment.
source "$(dirname "$0")/common.sh"
args=()
for t in 060 116 232 464; do
    case "$t" in
      060) temp=6.0 ;;
      116) temp=11.6 ;;
      232) temp=23.2 ;;
      464) temp=46.4 ;;
    esac
    args+=(--run "LMF:$temp:thermal_reference/th105_e06_r8_T$t")
    for scheme in HF HF2; do
        dir="fields_thermal/th105_e06_r8_${scheme}_T$t"
        if [[ "$t" == 116 ]]; then dir="fields/th105_e06_r8_$scheme"; fi
        args+=(--run "$scheme:$temp:$dir")
    done
done
# Use the original stamp from the release. New timestamps apply only to this replay.
python scripts/fields_collect.py "${args[@]}" --verify
python scripts/fields_selftest.py
python scripts/fields_run.py --confirm
python scripts/fields_run.py --sens all
python scripts/fields_posthoc.py --conditional results/interaction/conditional.json
python scripts/fields_rows.py
python scripts/fields_report.py
python scripts/fields_verify.py
