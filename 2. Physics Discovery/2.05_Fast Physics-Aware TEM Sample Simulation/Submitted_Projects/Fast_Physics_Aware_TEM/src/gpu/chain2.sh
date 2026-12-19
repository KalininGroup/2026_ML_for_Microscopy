#!/bin/bash
# chain2.sh : new base (exact film model) in memory -> small network (physics wave + film thickness) and, at the same time, the large one
D=$(cd "$(dirname "$0")" && pwd); source $D/../../env.sh; M=$HK/logs/milestones.txt; export DATA=/dev/shm/hakthon_$USER
until grep -q "^rebase finished" $M; do sleep 10; done
X="--extra $DATA/nomad_train $DATA/nomad_res --film exact"
bash $D/train.sh fast1 "$1" $3 "$2" --lr 6e-4 --fast --ch 48 96 192 --use 9 $X & A=$!
bash $D/train.sh unet5 "$4" $6 "$5" --lr 3e-4 --init $HK/data/unet4/last.pt $X & B=$!
wait $A $B; rm -rf $DATA; echo "chain2 finished $(date)" >> $M
