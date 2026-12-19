#!/usr/bin/env bash
set -euo pipefail
stage=${1:?stage}
for method in plain randomized pca; do
    for field in 0 3; do
        python -u robust/predict.py --root shifts --models models --stage "$stage" --out shiftpred --method "$method" --fov "$field" --device "$field"
    done
done
