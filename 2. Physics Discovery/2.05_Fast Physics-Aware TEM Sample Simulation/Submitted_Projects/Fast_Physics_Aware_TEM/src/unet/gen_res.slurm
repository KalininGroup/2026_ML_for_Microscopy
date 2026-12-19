#!/bin/bash
#SBATCH -J hk_gres
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt_short
#SBATCH -n 1
#SBATCH -c 2
#SBATCH --mem-per-cpu=6000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/gres_%A_%a.out
source /path/to/hakthon/env.sh; cd $HK/work/unet; export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python gen_res.py $HK/data/train $HK/data/train_res $N
