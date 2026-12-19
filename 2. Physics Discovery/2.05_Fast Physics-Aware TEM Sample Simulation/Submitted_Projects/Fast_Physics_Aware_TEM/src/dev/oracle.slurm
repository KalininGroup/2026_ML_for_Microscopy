#!/bin/bash
#SBATCH -J hk_or
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt_short
#SBATCH --array=0-33
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem-per-cpu=16000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/or_%A_%a.out
source /path/to/hakthon/env.sh; export OMP_NUM_THREADS=1
cd $HK/work; PYTHONPATH=$HK/work:$PYTHONPATH python -u dev/${SCRIPT:-oracle.py} $HK/data/twin_pairs
