#!/bin/bash
# quick.sh CARD WORKERS TAG CHECKPOINT SEED... : official draw with the network on a GPU; NOMAD as a seed: the NOMAD test frames
D=$(cd "$(dirname "$0")" && pwd); source $D/../../env.sh; export PYTHONPATH=$HK/MLM3_Challenges:$(dirname $D)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3 TRUTH=$HK/data/truth HK_RES=$4; W=$2; T=$3; shift 4; mkdir -p $TRUTH; cd $HK; S=$(dirname $D)/unet/solution_res.py
for s in "$@"; do
  if [ $s = NOMAD ]; then nice -n 10 python $D/../nomad/score.py $S data/nomad_score/$T.json $W; else nice -n 10 python $D/../dev/full_eval.py $S $s data/full/${T}__$s.json $W; fi; done
echo "quick $T $* finished $(date)" >> logs/milestones.txt
