#!/bin/bash
#SBATCH -J hk_cache
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt
#SBATCH --array=0-67
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem-per-cpu=8000
#SBATCH -t 02:00:00
#SBATCH -o /path/to/hakthon/logs/cache_%A_%a.out
source /path/to/hakthon/env.sh
python -u $HK/work/make_cache.py $HK/data/cache 2026 1 2 3
