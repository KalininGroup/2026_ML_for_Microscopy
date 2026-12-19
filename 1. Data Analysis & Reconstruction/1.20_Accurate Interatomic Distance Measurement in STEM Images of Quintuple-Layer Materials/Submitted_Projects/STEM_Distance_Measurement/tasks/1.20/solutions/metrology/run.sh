#!/bin/bash
# Replay in a fresh external directory. D = original organizer dataset.
set -euo pipefail
S=$(cd "$(dirname "$0")" && pwd)
: "${D:?set D to the supplied training directory}"
: "${R:?set R to an absolute, new output directory}"
: "${ATOMPY:?set ATOMPY to Python in the separate Atomap environment}"
[[ "$R" == /* && "$D" == /* && "$ATOMPY" == /* ]]
export R
PY=${PY:-python3}
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.55 PYTORCH_MPS_LOW_WATERMARK_RATIO=0.42
export PYTHONDONTWRITEBYTECODE=1
mkdir "$R"
mkdir -p "$R"/{atomap,simulation,unet,results}
cd "$S"
"$PY" test_metrology.py
"$PY" test_physics.py
"$ATOMPY" atomap_control/test_origin.py
"$PY" exchange.py "$D" "$R/unet/organizer"
"$PY" warp.py "$R/unet/organizer" "$R/unet/warp"
"$PY" -c 'from pathlib import Path; import os; from warp import warp; p=Path(os.environ["R"])/"unet";warp(p/"organizer",p/"trainwarp",True)'
generate_split() {
  "$PY" synthetic/generate.py "$R/simulation/$1" "$1" 0 "$2"
  "$PY" synthetic/verify.py "$R/simulation/$1"
}
generate_split train 1024
generate_split dev 8
for version in 0 1 2 3 4; do
  "$PY" train.py "$R/unet/organizer" "$R/unet/v${version}_37.npz" "$version" 37 --synthetic "$R/simulation/train"
done
for seed in 0 73; do
  "$PY" train.py "$R/unet/organizer" "$R/unet/v0_$seed.npz" 0 "$seed"
done
run_panel() {
  split=$1
  shift
  src=$R/simulation/$split
  start=0
  flags=()
  case "$split" in
    organizer) src=$R/unet/organizer; start=180; flags=(--beta-control) ;;
    warp) src=$R/unet/warp; flags=(--beta-control) ;;
  esac
  "$ATOMPY" atomap_control/predict.py "$src/inputs.csv" "$R/atomap/$split.csv" --start "$start"
  "$PY" predict.py "$src" "$R/unet/$split/atomap" --cached "$R/atomap/$split.csv" --start "$start"
  for id in "$@"; do
    dest=$R/unet/$split/$id
    "$PY" predict.py "$src" "$dest" --weights "$R/unet/$id.npz" --start "$start" ${flags[@]+"${flags[@]}"}
    "$PY" predict.py "$src" "$dest" --cached "$dest/centroid.csv" --start "$start"
  done
  if [[ "$split" == test ]]; then
    "$PY" compare.py "$R" test "$R/results/seeds" "$@" --no-controls
    set -- v0_37
  fi
  "$PY" compare.py "$R" "$split" "$R/results/$split" "$@"
  "$PY" distances_csv.py "$R" "$split"
}
run_panel organizer v0_37
"$PY" historical.py "$R"
run_panel warp v0_37
run_panel dev v0_37 v1_37 v2_37 v3_37 v4_37
shasum -a 256 "$S"/*.py "$S"/*/*.py "$R"/unet/*.npz > "$R/FREEZE"
generate_split test 12
generate_split review 8
"$PY" synthetic/verify.py "$R"/simulation/{train,dev,test,review}
run_panel test v0_37 v0_0 v0_73
run_panel review v0_37
if [[ -n "${ABPY:-}" ]]; then
  NUMBA_NUM_THREADS=1 FFTW_NUM_THREADS=1 "$ABPY" synthetic/multislice.py "$R"
  run_panel multislice v0_37
fi
"$PY" plot.py "$R/results"
"$PY" evidence.py "$R/results" "$R/evidence"
"$PY" audit.py "$R/simulation/review" "$R/results/audit" \
   Atomap="$R/atomap/review.csv" Atomap_fit="$R/unet/review/atomap/adaptive.csv" \
   v0_37_peak="$R/unet/review/v0_37/peak.csv" v0_37_centroid="$R/unet/review/v0_37/centroid.csv" \
   v0_37_periodic="$R/unet/review/v0_37/periodic.csv" v0_37_local="$R/unet/review/v0_37/local.csv" \
   v0_37_adaptive="$R/unet/review/v0_37/adaptive.csv" --check "$R/results/review"
