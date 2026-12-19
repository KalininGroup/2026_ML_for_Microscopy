#!/usr/bin/env bash
# Assemble the Drive-ready submission folder from the finished runs.
# Run from anywhere:  bash ~/michack3-trustworthy-atoms/ours/package_submission.sh
# Result: ~/trustworthy-atoms-submission/  and  ~/trustworthy-atoms-submission.zip

set -e
REPO=~/michack3-trustworthy-atoms
SUB=~/trustworthy-atoms-submission
O=$REPO/outputs/ours
cd "$REPO"

rm -rf "$SUB"
mkdir -p "$SUB"/{ours,frozen,results/final-ladder-test,results/final-experimental,results/analysis-06,results/validation,results/exploration,results/logs}

# code + notebook + README
cp ours/trustatoms.py ours/[0-9][0-9]_*.py ours/finalize.py ours/overnight.sh ours/package_submission.sh "$SUB/ours/"
cp ours/extras.sh "$SUB/ours/" 2>/dev/null || true
cp ours/trustworthy_atoms_final.ipynb "$SUB/"
cp ours/SUBMISSION_README.md "$SUB/README.md"
cp ours/requirements.txt "$SUB/requirements.txt"

# frozen method (settings + confidence models)
cp $O/frozen/frozen.json $O/frozen/confidence_models.joblib "$SUB/frozen/"
cp $O/frozen/risk_coverage_validation_oof.png "$SUB/results/validation/" 2>/dev/null || true

# synthetic test split: scorer outputs, CIs, per-noise tables, predictions (compressed)
T=$O/final-ladder-test
cp $T/summary.csv $T/paired_vs_official_gaussian.csv $T/per_noise.csv $T/per_image_all.csv $T/risk_coverage.png \
   "$SUB/results/final-ladder-test/"
cp -r $T/official "$SUB/results/final-ladder-test/official"
gzip -c $T/predictions.csv > "$SUB/results/final-ladder-test/predictions.csv.gz"
gzip -c $O/ladder500-test/images.csv > "$SUB/results/main_test_images.csv.gz"
gzip -c $O/ladder500-test-sigma/images.csv > "$SUB/results/sigma_test_images.csv.gz"

# experimental: everything (small)
cp -r $O/final-experimental/. "$SUB/results/final-experimental/"
cp -r $O/analysis-06/. "$SUB/results/analysis-06/"

# validation + exploration evidence
cp $O/ladder500-val/analysis.txt "$SUB/results/validation/03_validation_analysis.txt" 2>/dev/null || true
cp $O/ladder500-val/figs/*.png "$SUB/results/validation/" 2>/dev/null || true
cp $O/frozen_log.txt "$SUB/results/validation/04_confidence_model_log.txt" 2>/dev/null || true
cp $REPO/outputs/explore/*.png "$SUB/results/exploration/" 2>/dev/null || true
cp $O/logs/*.txt "$SUB/results/logs/" 2>/dev/null || true
for d in ladder500-val ladder500-test ladder500-test-sigma experimental; do
    [ -f $O/$d/run.json ] && cp $O/$d/run.json "$SUB/results/logs/run_${d}.json"
done

# extension results (stress tests, U-Net arm), when present
mkdir -p "$SUB/results/extensions"
for d in stress stress-classical final-ladder-test-unet final-experimental-unet analysis-06-unet frozen-unet; do
    if [ -d $O/$d ]; then
        mkdir -p "$SUB/results/extensions/$d"
        find $O/$d -maxdepth 1 -type f ! -name "predictions.csv" ! -name "per_image_all.csv" ! -name "stress_per_image.csv" ! -name "vacancy_residual_per_image.csv" \
            -exec cp {} "$SUB/results/extensions/$d/" \;
        [ -f $O/$d/predictions.csv ] && gzip -c $O/$d/predictions.csv > "$SUB/results/extensions/$d/predictions.csv.gz"
        [ -f $O/$d/per_image_all.csv ] && gzip -c $O/$d/per_image_all.csv > "$SUB/results/extensions/$d/per_image_all.csv.gz"
        [ -f $O/$d/stress_per_image.csv ] && gzip -c $O/$d/stress_per_image.csv > "$SUB/results/extensions/$d/stress_per_image.csv.gz"
        [ -f $O/$d/vacancy_residual_per_image.csv ] && gzip -c $O/$d/vacancy_residual_per_image.csv > "$SUB/results/extensions/$d/vacancy_residual_per_image.csv.gz"
    fi
done
[ -f $O/unet/unet.pt ] && mkdir -p "$SUB/frozen-unet" && cp $O/unet/unet.pt $O/unet/train_log.json "$SUB/frozen-unet/"
[ -d $O/frozen-unet ] && cp $O/frozen-unet/* "$SUB/frozen-unet/" 2>/dev/null
[ -f $O/extras_report.txt ] && cp $O/extras_report.txt "$SUB/results/extensions/"

cd ~ && rm -f trustworthy-atoms-submission.zip && zip -qr trustworthy-atoms-submission.zip trustworthy-atoms-submission
echo "Folder: $SUB"
echo "Next: python ours/finalize.py  (rebuilds results/missing_extra_full_coverage.csv and results/error_vs_coverage.*, re-executes the notebook, re-zips)"
du -sh "$SUB" ~/trustworthy-atoms-submission.zip
