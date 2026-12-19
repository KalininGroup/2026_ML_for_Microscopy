#!/usr/bin/env bash
# 5-fold evaluation (one process per fold in parallel), then the tables, figures and per-volume
# physics.   caffeinate -i bash run_all.sh
#
# This folder is expected inside a SEM-FASTGym checkout (REPO defaults to the parent folder).
#
#   bash run_all.sh                  64 start points per held-out volume, every method
#   EXHAUSTIVE=1 bash run_all.sh     also our controllers from every recorded start point
#                                    (25,346 episodes per method, 1 to 1.5 hours on a laptop)
#   ANALYSIS_ONLY=1 bash run_all.sh  no evaluation: rebuild final/ and figures/ from the episode
#                                    files already in results_cv5/ and results_exh/
#
# A fold is evaluated unless its marker file ($OUT/.done_*) exists, so a fresh clone re-runs
# everything and overwrites the shipped episode files; `git status` afterwards shows whether
# anything changed. Markers make an interrupted run resumable.
#
# The retrained PPO comes from ppo_retrained/ (the agents behind the README numbers). To use
# agents you trained yourself with train_fair_rl.sh:
#   PPO_BUNDLES="$REPO/outputs/deploy" PPO_RUNS="$REPO/outputs/runs/cv5_plain47_64_64_32" bash run_all.sh
set -uo pipefail
cd "$(dirname "$0")"
R="${REPO:-$(cd .. && pwd)}"
D="${DATA:-$R/data/sem_fastgym_v1}"
OUT="${OUT:-results_cv5}"
EXH="${EXH:-results_exh}"
FINAL="${FINAL:-final}"
PPO_BUNDLES="${PPO_BUNDLES:-$PWD/ppo_retrained/deploy}"
PPO_RUNS="${PPO_RUNS:-$PWD/ppo_retrained/runs}"
export OMP_NUM_THREADS=2
common=(--data "$D" --repo "$R" --workers 2 --probe-set z --no-calibrate)
mkdir -p logs logs_exh figures "$OUT"
stamp() { echo "[$(date +%H:%M:%S)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }

[ -f "$D/volumes.csv" ] || die "dataset not found at $D (run scripts/download_dataset.py in the SEM-FASTGym checkout, or set DATA)"
[ -f "$PPO_BUNDLES/cv5_fold0/policy.onnx" ] || die "retrained PPO bundles not found at $PPO_BUNDLES"

# Spectrum tables once, before the folds start in parallel (they all read the same files).
python -m pdafas.run_eval "${common[@]}" --out "$OUT" --tables-only --workers 6 || die "building the spectrum tables failed"

# Start a command in the background unless its marker exists; the marker is written only on success.
pids=()
launch() {            # launch MARKER LOGFILE command...
  local marker="$1" log="$2"; shift 2
  [ -f "$marker" ] && return 0
  ( "$@" > "$log" 2>&1 && touch "$marker" ) &
  pids+=("$!:$log")
}
wait_all() {
  local failed=0 p
  for p in ${pids[@]+"${pids[@]}"}; do
    wait "${p%%:*}" || { echo "ERROR: a job failed, see ${p#*:}" >&2; failed=1; }
  done
  pids=()
  [ "$failed" = 0 ] || exit 1
}

if [ "${ANALYSIS_ONLY:-0}" != 1 ]; then
  # 64 identical start points per held-out volume for every method. Fold 0 also runs the two
  # diagnostic methods (naive hill climb, repeated jump without refine).
  for k in 0 1 2 3 4; do
    methods=(stop phys_hill pd_phys rl)
    [ "$k" = 0 ] && methods=(stop hill phys_hill pd_verify pd_phys rl)
    launch "$OUT/.done_64_fold$k" "logs/fold$k.log" \
      python -m pdafas.run_eval "${common[@]}" --starts 64 --out "$OUT" --folds "$k" --methods "${methods[@]}"
  done
  # the PPO marker is tied to the agents it was made with: other agents are always re-run
  PPO_TAG="$(cat "$PPO_BUNDLES"/cv5_fold*/policy.onnx | cksum | cut -d" " -f1)"
  launch "$OUT/.done_64_rl_cv_$PPO_TAG" logs/rl_cv.log \
    python -m pdafas.run_eval "${common[@]}" --starts 64 --out "$OUT" --folds 0 1 2 3 4 --methods rl_cv \
      --rl-cv "$PPO_BUNDLES/cv5_fold{fold}"
  stamp "64-start evaluation: ${#pids[@]} jobs started; progress: tail -f logs/*.log"
  wait_all
  stamp "64-start evaluation finished"
  grep -h "success=" logs/*.log 2>/dev/null

  if [ "${EXHAUSTIVE:-0}" = 1 ]; then
    # Same fitted models and bands as above, every recorded start point instead of 64 per volume.
    mkdir -p "$EXH/models"
    cp -Rp "$OUT/models/." "$EXH/models/"
    ln -sfn "$(cd "$OUT/tables_v2" && pwd)" "$EXH/tables_v2"
    for k in 0 1 2 3 4; do
      launch "$EXH/.done_all_fold$k" "logs_exh/fold$k.log" \
        env OMP_NUM_THREADS=1 python -m pdafas.run_eval "${common[@]}" --starts 0 --out "$EXH" --folds "$k" \
          --methods pd_phys phys_hill
    done
    stamp "every-start evaluation: ${#pids[@]} jobs started; progress: tail -f logs_exh/*.log"
    wait_all
    stamp "every-start evaluation finished"
  fi
fi

set -e
python -m pdafas.summarize "$OUT" --out "$FINAL"
python -m pdafas.physics --tables "$OUT/tables_v2" --data "$D" --episodes "$OUT/episodes" --out "$FINAL"
python -m pdafas.figures --results "$OUT" --out "$FINAL"
python -m pdafas.failures --results "$OUT" --out "$FINAL"
if ls "$EXH"/episodes/pd_phys_fold*.csv > /dev/null 2>&1; then
  mkdir -p "$EXH/models"
  cp -p "$OUT/models/"fold*_band.json "$EXH/models/"
  ln -sfn "$(cd "$OUT/tables_v2" && pwd)" "$EXH/tables_v2"
  python -m pdafas.exhaustive --ours "$EXH" --ppo-runs "$PPO_RUNS" --data "$D" --out "$FINAL"
  python -m pdafas.failures --results "$EXH" --out "$FINAL" --name failures_exhaustive.md
fi
python -m pdafas.side_numbers --results "$OUT" --exh "$EXH" --ppo-runs "$PPO_RUNS" --data "$D" --repo "$R" --out "$FINAL"
cp "$FINAL"/*.png figures/
stamp "done: $FINAL/*.md, $FINAL/physics_per_volume.csv, figures/*.png"
