#!/bin/bash
#SBATCH -J hk_eval
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt_short
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem-per-cpu=3000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/eval_%A_%a.out
source /path/to/hakthon/env.sh; export OMP_NUM_THREADS=8 PYTHONPATH=$HK/work/unet:$PYTHONPATH HK_BEAMNET=${HK_BEAMNET:-$HK/data/beamnet} HK_CKPT=${HK_CKPT:-$HK/data/unet2/last.pt}
python -u $HK/work/evalcache.py $MOD $HK/data/$TAG $SEL
