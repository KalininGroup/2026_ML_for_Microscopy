#!/bin/bash
#SBATCH -J hk_unet
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p acc_short
#SBATCH --gres=gpu:rtx6000:1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem-per-cpu=11000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/unet_%j.out
source /path/to/hakthon/env.sh; cd $HK/work/unet; export TMPDIR=$HK/tmp/$SLURM_JOB_ID; mkdir -p $TMPDIR; export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/ind TRITON_CACHE_DIR=$TMPDIR/tri; nvidia-smi -L
python -u train.py $HK/data/train $HK/data/$RUN --chunk 26 $ARGS || sleep 60
rm -rf $TMPDIR
