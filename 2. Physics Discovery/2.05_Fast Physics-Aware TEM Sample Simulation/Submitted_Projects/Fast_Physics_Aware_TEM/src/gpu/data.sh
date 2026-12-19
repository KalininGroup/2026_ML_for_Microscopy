#!/bin/bash
# Training data for the correction network: reference patches (particles, films), then the physics waves. data.sh WORKERS
D=$(cd "$(dirname "$0")" && pwd); W=${1:-48}
ONLY=waves bash $D/workers.sh $W gen python -u gen.py $D/../../data/train
bash $D/workers.sh $W gres python -u gen_res.py $D/../../data/train $D/../../data/train_res
