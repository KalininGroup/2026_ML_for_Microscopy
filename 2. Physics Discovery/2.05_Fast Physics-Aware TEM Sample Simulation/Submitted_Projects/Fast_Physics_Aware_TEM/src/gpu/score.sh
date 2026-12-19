#!/bin/bash
# score.sh SOLUTION TAG WORKERS SEED... : official draw, specimens in parallel, on the CPU
D=$(cd "$(dirname "$0")" && pwd); source $D/../../env.sh; SOL=$1; TAG=$2; W=$3; shift 3
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= HK_RES=${HK_RES:-$HK/data/unet3/last.pt}; mkdir -p $HK/data/full $HK/logs
for s in "$@"; do f=$HK/data/full/${TAG}__$s.json; [ -e $f ] && continue
  if [ $SOL = ceiling ]; then nice -n 10 python $D/../dev/ceiling_full.py $s $HK/data/full; else nice -n 10 python $D/../dev/full_eval.py $D/../$SOL $s $f $W; fi; done >> $HK/logs/score_$TAG.out 2>&1
echo "score $TAG finished $(date)" >> $HK/logs/milestones.txt
