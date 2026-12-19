#!/bin/bash
#SBATCH -J hk_beam
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p acc_short
#SBATCH --gres=gpu:rtx6000:1
#SBATCH --array=0-2
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem-per-cpu=6000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/beam2_%A_%a.out
source /path/to/hakthon/env.sh; cd $HK/work/unet; export TMPDIR=$HK/tmp/$SLURM_JOB_ID; mkdir -p $TMPDIR; export TORCHINDUCTOR_CACHE_DIR=$TMPDIR/ind TRITON_CACHE_DIR=$TMPDIR/tri; nvidia-smi -L
python -u beamnet.py train $HK/data/beamnet2 25 $SLURM_ARRAY_TASK_ID
rm -rf $TMPDIR
