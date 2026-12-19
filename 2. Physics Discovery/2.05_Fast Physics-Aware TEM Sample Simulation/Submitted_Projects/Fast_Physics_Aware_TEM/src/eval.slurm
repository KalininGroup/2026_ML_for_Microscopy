#!/bin/bash
#SBATCH -J hk_eval
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt_short
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem-per-cpu=6000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/eval_%A_%a.out
source /path/to/hakthon/env.sh
python -u $HK/work/evalcache.py $MOD $HK/data/$TAG $SEL
