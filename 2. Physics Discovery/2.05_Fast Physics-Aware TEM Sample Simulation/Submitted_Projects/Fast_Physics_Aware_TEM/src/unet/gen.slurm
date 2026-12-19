#!/bin/bash
#SBATCH -J hk_gen
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt
#SBATCH --array=0-119
#SBATCH -n 1
#SBATCH -c 1
#SBATCH --mem-per-cpu=8000
#SBATCH -t 04:00:00
#SBATCH -o /path/to/hakthon/logs/gen_%A_%a.out
source /path/to/hakthon/env.sh; cd $HK/work/unet
python -u gen.py $HK/data/train
