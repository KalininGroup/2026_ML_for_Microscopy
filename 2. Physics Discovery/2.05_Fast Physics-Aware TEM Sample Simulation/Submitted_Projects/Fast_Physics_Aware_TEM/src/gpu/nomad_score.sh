#!/bin/bash
# Every version on the NOMAD test frames (realisation 06027, 11 specimens x 10 frames), on the CPU; versions done before are skipped
D=$(cd "$(dirname "$0")" && pwd); source $D/../../env.sh; export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=; O=$HK/data/nomad_score; mkdir -p $O
run() { [ -e $O/$1.json ] || HK_RES=$3 nice -n 10 python $D/../nomad/score.py $2 $O/$1.json 10 >> $HK/logs/nomad_score.out 2>&1; }
W=$HK/work; run ceiling ceiling; run solution $W/solution.py; run solution_meso $W/solution_meso.py; run mix $W/unet/solution_mix.py
for k in 3 4; do [ -e $HK/data/unet$k/done ] && run unet$k $W/unet/solution_res.py $HK/data/unet$k/last.pt; done
echo "NOMAD scores finished $(date)" >> $HK/logs/milestones.txt
