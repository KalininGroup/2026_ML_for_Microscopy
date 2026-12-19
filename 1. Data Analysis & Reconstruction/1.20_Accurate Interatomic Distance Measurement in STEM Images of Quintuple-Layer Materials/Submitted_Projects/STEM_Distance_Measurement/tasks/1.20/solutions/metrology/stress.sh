#!/bin/bash
# New output and frozen original seed-37 checkpoint, both absolute paths.
set -euo pipefail
cd "$(dirname "$0")"
: "${PY:?main Python}" "${ATOMPY:?Atomap Python}" "${ABPY:?abTEM Python}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 FFTW_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg ABTEM_DEVICE=cpu
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.55 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.42
out=$1
[[ "$out" == /* ]]
if [[ "${2:-}" != --score-only ]]; then
    [[ "$2" == /* ]]
    mkdir "$out"
    cp "$2" "$out/frozen.npz"
    "$ABPY" synthetic/stress.py "$out"
fi
"$PY" test_stress.py "$out"
mkdir "$out/atomap"
for tag in thin counts; do
    src="$out/simulation/$tag"
    preds="$out/unet/$tag"
    net="$preds/v0_37"
    dest="$out/results/$tag"
    "$PY" test_metrology.py "$src"
    "$ATOMPY" atomap_control/predict.py "$src/inputs.csv" "$out/atomap/$tag.csv"
    "$PY" predict.py "$src" "$preds/atomap" --cached "$out/atomap/$tag.csv"
    "$PY" predict.py "$src" "$net" --weights "$out/frozen.npz"
    "$PY" predict.py "$src" "$net" --cached "$net/centroid.csv"
    "$PY" compare.py "$out" "$tag" "$dest" v0_37
    "$PY" distances_csv.py "$out" "$tag"
    "$PY" audit.py "$src" "$dest/audit" Atomap="$out/atomap/$tag.csv" \
      Atomap_fit="$preds/atomap/adaptive.csv" v0_37_peak="$net/peak.csv" \
      v0_37_centroid="$net/centroid.csv" v0_37_periodic="$net/periodic.csv" \
      v0_37_local="$net/local.csv" v0_37_adaptive="$net/adaptive.csv" --stress --check "$dest"
done
