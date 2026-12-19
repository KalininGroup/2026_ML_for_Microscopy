#!/usr/bin/env bash
# Challenge 1.8 - segmentation quality assessment without ground truth.
# Reproduces everything in results/ and figures/ from source.
#
#   bash run_all.sh                 # planted-truth battery only (no real data needed)
#   bash run_all.sh /path/to/root   # also scores the real FIB-SEM release
#
# The second argument is the directory that holds data.csv, key.csv,
# labels.csv and the data/ tree unpacked from the Zenodo archive data.zip.
set -euo pipefail
cd "$(dirname "$0")"

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS

# python3 -P keeps the script's own directory off sys.path, so nothing is
# imported out of a data folder. ("-I" would also drop the user site-packages
# that hold scipy, skimage and scikit-learn on this machine.)
PY="python3 -P"
mkdir -p results results/seed2 figures

echo "== 1. planted truth: generate synthetic data with known degradations =="
$PY src/make_planted.py --out data/planted --bases 3 --trials 40

echo "== 2. control battery P1-P5 through the production entry point =="
$PY src/run_battery.py --synth data/planted --out results/

echo "== 3. comparator self-test, then a planted mismatch that must fail =="
$PY src/make_synth_key.py --truth data/planted/truth_recov.csv \
    --out results/planted_recov_key.csv
$PY src/make_synth_key.py --truth data/planted/truth_recovhard.csv \
    --out results/planted_recovhard_key.csv
$PY src/evaluate_key.py --scores results/planted_recov_scores.csv \
    --key results/planted_recov_key.csv \
    --labels data/planted/labels_recov.csv --root data/planted \
    --out results --tag selftest
$PY src/evaluate_key.py --scores results/planted_recov_scores.csv \
    --key results/planted_recov_key.csv \
    --labels data/planted/labels_recov.csv \
    --out results --tag selftest_shuffled --shuffle-key
$PY src/evaluate_key.py --scores results/planted_recovhard_scores.csv \
    --key results/planted_recovhard_key.csv \
    --labels data/planted/labels_recovhard.csv --root data/planted \
    --out results --tag selftesthard

echo "== 3b. review-triage check against planted truth =="
$PY src/triage_check.py --scores results/planted_recov_scores.csv \
    --truth data/planted/truth_recov.csv --out results/triage_easy.json
$PY src/triage_check.py --scores results/planted_recovhard_scores.csv \
    --truth data/planted/truth_recovhard.csv --out results/triage_hard.json

echo "== 3b2. component ablation against planted truth =="
$PY src/component_table.py --scores results/planted_recov_scores.csv \
    --truth data/planted/truth_recov.csv --out results/component_table_easy.csv
$PY src/component_table.py --scores results/planted_recovhard_scores.csv \
    --truth data/planted/truth_recovhard.csv --out results/component_table_hard.csv
$PY src/component_spread.py --scores results/planted_recovhard_scores.csv \
    --out results/planted_component_spread.json

echo "== 3c. independent re-draw: the whole synthetic set from another seed =="
$PY src/make_planted.py --out data/planted_seed2 --bases 3 --trials 40 --seed 777
$PY src/run_battery.py --synth data/planted_seed2 --out results/seed2/
$PY src/triage_check.py --scores results/seed2/planted_recov_scores.csv \
    --truth data/planted_seed2/truth_recov.csv --out results/seed2/triage_easy.json
$PY src/triage_check.py --scores results/seed2/planted_recovhard_scores.csv \
    --truth data/planted_seed2/truth_recovhard.csv --out results/seed2/triage_hard.json

echo "== 4. suspicion maps for the figure =="
$PY src/score.py --labels data/planted/labels_recovhard.csv \
    --root data/planted --out results/_maps_scores.csv --limit 8 \
    --maps results/maps

if [ $# -ge 1 ]; then
  ROOT="$1"
  for f in labels.csv key.csv; do
    if [ ! -f "$ROOT/$f" ]; then
      echo "ERROR: $ROOT/$f is missing." >&2
      echo "The release directory must hold labels.csv, key.csv and the" >&2
      echo "data/ tree unpacked from the Zenodo archive data.zip." >&2
      exit 1
    fi
  done
  echo "== 5. real FIB-SEM release at $ROOT =="
  $PY src/preflight.py --labels "$ROOT/labels.csv" --root "$ROOT" --limit 10
  # no --maps on the full set: a float32 map per candidate is several GB.
  # Three shards at one thread each is about 3x faster than one process.
  for k in 0 1 2; do
    $PY src/score.py --labels "$ROOT/labels.csv" --root "$ROOT" \
        --out results/real_scores_shard$k.csv --shard $k/3 &
  done
  wait
  $PY src/merge_shards.py --out results/real_scores.csv \
      results/real_scores_shard0.csv results/real_scores_shard1.csv \
      results/real_scores_shard2.csv
  # suspicion maps for a handful of images only, for the figure
  $PY src/score.py --labels "$ROOT/labels.csv" --root "$ROOT" \
      --out results/real_maps_scores.csv --limit 4 --maps results/real_maps
  echo "== 5b. key-free diagnostic: within-image against between-image spread =="
  $PY src/component_spread.py --scores results/real_scores.csv \
      --out results/real_component_spread.json
  echo "== 6. held-out oracle, read once, after the freeze =="
  $PY src/evaluate_key.py --scores results/real_scores.csv \
      --key "$ROOT/key.csv" --labels "$ROOT/labels.csv" --root "$ROOT" \
      --out results --tag real
  echo "== 6b. post-hoc variants, labelled as hypotheses not results =="
  $PY src/real_variants.py --scores results/real_scores.csv \
      --key "$ROOT/key.csv" --out results/real_variants.csv
else
  echo "== 5-6. skipped: no real-data root given =="
fi

echo "== 7. figures =="
if [ $# -ge 1 ]; then
  $PY src/figures.py --results results --synth data/planted --figdir figures \
      --maps results/maps --real-maps results/real_maps --real-root "$1"
else
  $PY src/figures.py --results results --synth data/planted --figdir figures \
      --maps results/maps
fi
echo "done"
