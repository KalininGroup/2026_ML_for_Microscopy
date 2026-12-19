#!/bin/bash
# train.sh RUN "GPUS" HOURS "BATCH PER GPU" ARGS... : train.py with one process per card, e.g. "5 4 3 1" and "6 4 2 2" (the first card also
# validates and saves); after an error it goes on from the last saved state
D=$(cd "$(dirname "$0")" && pwd); source $D/../../env.sh; export PYTHONPATH=$HK/MLM3_Challenges:$(dirname $D); cd $D/../unet; RUN=$1; G=($2); H=$3; B=$4; shift 4; M=$HK/logs/milestones.txt
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(IFS=,; echo "${G[*]}") OMP_NUM_THREADS=4 TMPDIR=$HK/tmp PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True; mkdir -p $TMPDIR
for try in 1 2 3 4 5; do [ -e $HK/data/$RUN/done ] && break
  trap 'kill ${P[@]} 2>/dev/null; exit 1' TERM INT
  P=(); export PORT=$((29500 + RANDOM % 400))
  for r in $(seq 0 $((${#G[@]}-1))); do RANK=$r nice -n 10 python -u train.py ${DATA:-$HK/data}/train $HK/data/$RUN --res ${DATA:-$HK/data}/train_res --hours $H --cards $B "$@" >> $HK/logs/$RUN.out 2>&1 < /dev/null & P+=($!); done
  while true; do sleep 5; n=0; for p in ${P[@]}; do kill -0 $p 2>/dev/null && n=$((n+1)); done
    [ $n = 0 ] && break; [ $n -lt ${#P[@]} ] && { sleep 60; kill ${P[@]} 2>/dev/null; }; done          # one process gone: stop the others too
  [ -e $HK/data/$RUN/done ] || { echo "$RUN stopped with an error, try $try $(date)" >> $M; sleep 30; }
done
[ -e $HK/data/$RUN/done ] && echo "$RUN finished $(date)" >> $M || echo "$RUN NOT finished $(date)" >> $M
