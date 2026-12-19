#!/bin/bash
# chain.sh "GPUS" "BATCH PER GPU" HOURS1 HOURS2 : correction network on our data, then more training with the NOMAD patches added; scores on the official draw and
# on the NOMAD realisation that was kept for testing. Runs on a machine without SLURM.
D=$(cd "$(dirname "$0")" && pwd); source $D/../../env.sh; M=$HK/logs/milestones.txt; U=$HK/work/unet; S="201 202 203 204 205 101 102 103 105 777 2026 4242"
export DATA=/dev/shm/hakthon_$USER
until [ $(grep -c "^toram" $M) -ge 4 ]; do sleep 10; done
bash $D/train.sh unet3 "$1" $3 "$2" --lr 3e-4 --init $U/unet.pt
[ -e $HK/data/unet3/done ] && bash $D/train.sh unet4 "$1" $4 "$2" --lr 1.5e-4 --ft $HK/data/unet3/last.pt --extra $DATA/nomad_train $DATA/nomad_res &
T=$!
until [ -e $HK/data/unet3/done ] || ! kill -0 $T 2>/dev/null; do sleep 60; done
[ -e $HK/data/unet3/done ] && HK_RES=$HK/data/unet3/last.pt bash $D/score.sh unet/solution_res.py res 8 $S
wait $T; rm -rf $DATA                                          # give the memory back
[ -e $HK/data/unet4/done ] && HK_RES=$HK/data/unet4/last.pt bash $D/score.sh unet/solution_res.py resn 8 $S
bash $D/nomad_score.sh; echo "ALL finished $(date)" >> $M
