#!/bin/bash
#SBATCH -J hk_off2a
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt
#SBATCH --array=0-33
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem-per-cpu=5000
#SBATCH -t 01:30:00
#SBATCH -o /path/to/hakthon/logs/off2a_%A_%a.out
source /path/to/hakthon/env.sh; export OMP_NUM_THREADS=4
source $HK/work/dev/twin_start.sh
S=($(python -c "from mlm3 import hrtem_desc as h; print(*h.SAMPLES)")); i=$SLURM_ARRAY_TASK_ID; SEEDS=(${SEEDS:-777 4242}); s=${S[$((i%17))]}; seed=${SEEDS[$((i/17))]}
O=$HK/data/${OUTD:-official2a}; mkdir -p $O; V=${SOL:-solution_track2}
python -u $HK/work/dev/official2a.py $HK/work/$V.py $s $seed $O/${V}__${s}__$seed.json
pkill -P $$ ; pkill -u $USER -f -- "--port $TWPORT " ; true
