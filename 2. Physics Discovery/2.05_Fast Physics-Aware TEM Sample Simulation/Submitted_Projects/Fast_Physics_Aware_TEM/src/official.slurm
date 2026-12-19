#!/bin/bash
#SBATCH -J hk_off
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt_short
#SBATCH --array=0-67
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem-per-cpu=8000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/off_%A_%a.out
source /path/to/hakthon/env.sh
S=($(python -c "from mlm3 import hrtem_desc as h; print(*h.SAMPLES)")); i=$SLURM_ARRAY_TASK_ID
s=${S[$((i%17))]}; seed=$([ $((i/17%2)) = 0 ] && echo 777 || echo 4242); v=$([ $i -lt 34 ] && echo solution || echo solution_meso)
mkdir -p $HK/data/${OUTD:-official}; python -m mlm3.hrtem_desc $HK/work/$v.py --samples $s --seed $seed --out $HK/data/${OUTD:-official}/${v}__${s}__$seed.json
