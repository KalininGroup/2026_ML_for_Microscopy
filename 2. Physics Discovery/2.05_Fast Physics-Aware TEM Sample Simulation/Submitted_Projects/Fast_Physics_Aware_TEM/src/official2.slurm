#!/bin/bash
#SBATCH -J hk_off2
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt_short
#SBATCH --array=0-33
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem-per-cpu=16000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/off2_%A_%a.out
source /path/to/hakthon/env.sh
S=($(python -c "from mlm3 import hrtem_desc as h; print(*h.SAMPLES)")); i=$SLURM_ARRAY_TASK_ID; SEEDS=(${SEEDS:-31 555})
s=${S[$((i%17))]}; seed=${SEEDS[$((i/17))]}; v=${SOL:-solution_track2}; O=$HK/data/${OUTD:-official2}
mkdir -p $O; python -m mlm3.hrtem $HK/work/$v.py --backend harness --samples $s --seed $seed --positions 2 --out $O/${v}__${s}__$seed.json
