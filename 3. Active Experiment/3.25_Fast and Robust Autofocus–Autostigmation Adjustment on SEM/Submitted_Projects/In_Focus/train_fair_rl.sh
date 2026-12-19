#!/usr/bin/env bash
# Retrain the authors' PPO agent once per cross-validation fold, so it never sees its test
# volumes, using the repository's own pipeline (scripts/run_cv5.py). Then export each fold to
# an ONNX bundle that `python -m pdafas.run_eval --methods rl_cv --rl-cv ...` can load.
#
#   bash train_fair_rl.sh                  # all 5 folds, seed 0
#   SEEDS="0 1 2" bash train_fair_rl.sh    # the repository's three seeds (seeds beyond the
#                                          # first are used only by pdafas.exhaustive)
#   FOLDS="0" bash train_fair_rl.sh        # fold 0 only
set -euo pipefail
REPO="${REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
FOLDS="${FOLDS:-0 1 2 3 4}"
SEEDS="${SEEDS:-0}"
WORKERS="${WORKERS:-5}"
EXPORT_SEED="${SEEDS%% *}"
cd "$REPO"
stamp() { echo "[$(date +%H:%M:%S)] $*"; }

stamp "1/5 feature tables"
python scripts/build_feature_tables.py --workers 6
python scripts/build_oob_tables.py --margin 3 --workers 6
python scripts/precompute_interpolation_tables.py

stamp "2/5 smoke test of train -> evaluate -> export on fold 0 (about a minute)"
python scripts/run_cv5.py --seeds 0 --folds 0 --smoke --workers 1
python scripts/export_deployment_bundle.py \
    --run-dir outputs/runs/cv5_smoke/seed0/cv5_plain47_64_64_32_fold0 \
    --output outputs/deploy/smoke_fold0 --check-samples 200
stamp "smoke test passed"

stamp "3/5 full PPO training, seeds: $SEEDS, folds: $FOLDS (3.5M steps each, $WORKERS runs in parallel)"
# shellcheck disable=SC2086
python scripts/run_cv5.py --seeds $SEEDS --folds $FOLDS --workers "$WORKERS" --skip-existing

stamp "4/5 export ONNX bundles (seed $EXPORT_SEED)"
for f in $FOLDS; do
    python scripts/export_deployment_bundle.py \
        --run-dir "outputs/runs/cv5_plain47_64_64_32/seed$EXPORT_SEED/cv5_plain47_64_64_32_fold$f" \
        --output "outputs/deploy/cv5_fold$f"
done

stamp "5/5 done. Held-out RL bundles: $REPO/outputs/deploy/cv5_fold{0..4}"
stamp "Repository's own exhaustive held-out eval: outputs/runs/cv5_plain47_64_64_32/seed*/*/eval_val_final.csv"
stamp "Use them:  PPO_BUNDLES=\"$REPO/outputs/deploy\" PPO_RUNS=\"$REPO/outputs/runs/cv5_plain47_64_64_32\" EXHAUSTIVE=1 bash run_all.sh"
