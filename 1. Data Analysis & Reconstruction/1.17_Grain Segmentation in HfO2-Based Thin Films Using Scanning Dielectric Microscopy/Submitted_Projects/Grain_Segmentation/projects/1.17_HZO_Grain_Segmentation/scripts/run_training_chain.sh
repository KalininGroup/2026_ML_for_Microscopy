#!/usr/bin/env bash
# Sequential CPU training chain (resumable: each step skips models that already exist).
set -u
cd "$(dirname "$0")/.."
PY=~/venvs/grainfuse/bin/python
L=results/phase5/logs
$PY scripts/run_reconstruction.py train-syn  >> $L/train_syn.log 2>&1
$PY scripts/run_reconstruction.py train-real >> $L/train_real.log 2>&1
$PY scripts/train_s7_unet.py 800            >> $L/train_s7.log 2>&1
$PY scripts/run_reconstruction.py train-t6   >> $L/train_t6.log 2>&1
echo CHAIN_DONE >> $L/train_chain.done
