#!/bin/bash
#SBATCH -J hk_tw
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt_short
#SBATCH --array=0-16
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem-per-cpu=5000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/tw_%A_%a.out
source /path/to/hakthon/env.sh; export OMP_NUM_THREADS=4
source $HK/work/dev/twin_start.sh
python -u $HK/work/dev/twin_pairs.py $HK/data/twin_pairs ${SEED:-61}
pkill -P $$ ; pkill -u $USER -f -- "--port $TWPORT " ; true
