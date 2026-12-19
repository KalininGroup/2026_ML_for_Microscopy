#!/usr/bin/env bash
source "$(dirname "$0")/common.sh"
# For CPU-only inference set LADDER_CPU=1. The underlying solver inputs are required.
opt=()
if [[ "${LADDER_CPU:-0}" == 1 ]]; then opt+=(--cpu); fi
export DEVICES="$D"
out=results/ladder
g=work/grid_ladder
r=work/ref_ladder
mkdir -p "$g" "$r" "$out"
for f in 0 3; do
    noise=1
    parts=5
    if [[ "$f" == 0 ]]; then noise=1,2; parts=7; fi
    conf=(--fov "$f" --phase confirm --noise "$noise" "${opt[@]}")
    for ((part=0;part<parts;part++)); do
        python -u scripts/mismatch_ladder.py "${conf[@]}" --scope grid --part "$part/$parts" --out "$g"
    done
    python -u scripts/mismatch_ladder.py "${conf[@]}" --scope reference --out "$r"
    python scripts/assemble_ladder.py --grid "$g" --reference "$r" --out "$out" --fov "$f"
    python scripts/ladder_real.py --fov "$f" --out "$out" "${opt[@]}"
    conf=(--dir "$out" --phase confirm --fov "$f" --real "$out/real_fov$f.json")
    python scripts/ladder_analyze.py "${conf[@]}"
    python scripts/ladder_intervals.py "${conf[@]}" --check "$out/analysis_confirm_fov$f.json"
    python scripts/audit_ladder.py --fov "$f" --dir "$out"
    python scripts/ladder_learned.py --fov "$f" --dir "$out" --procs "${PCA_WORKERS:-1}"
    python scripts/check_classifier.py --fov "$f" --dir "$out"
done
