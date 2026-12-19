#!/bin/bash
# SOL=path of the solution below work, TAG=name of the results; the array index is the test seed
#SBATCH -J hk_fe
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt_short
#SBATCH -n 1
#SBATCH -c 48
#SBATCH --mem-per-cpu=3000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/fe_%x_%A_%a.out
source /path/to/hakthon/env.sh; export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 HK_CKPT=${CKPT:-$HK/data/unet2/last.pt} HK_BEAMNET=$HK/data/beamnet2
mkdir -p $HK/data/full; python $HK/work/dev/full_eval.py $HK/work/$SOL $SLURM_ARRAY_TASK_ID $HK/data/full/${TAG}__$SLURM_ARRAY_TASK_ID.json 6
