#!/usr/bin/env bash
# Chains the full_v1 evaluation once all 30 weights are present. Usage: bash eval/pipeline_full_v1.sh
set -e
cd "$(dirname "$0")/.."
until [ "$(ls weights/full_v1/*/*.pt 2>/dev/null | wc -l)" -ge 30 ]; do sleep 60; done
sleep 30  # let the last .json finish writing
export PYTHONIOENCODING=utf-8
python seg/evaluate.py --config full_v1 > results/seg/eval_full_v1.log 2>&1
python eval/run_policies.py --config full_v1 > results/policies/run_full_v1.log 2>&1
python eval/ds_segment.py --config full_v1 > results/domain_shift/seg_full_v1.log 2>&1
python eval/ds_policies.py --config full_v1 > results/domain_shift/policies_full_v1.log 2>&1
echo PIPELINE_OK
