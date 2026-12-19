#!/bin/bash
#SBATCH -J hk_unet
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p acc
#SBATCH --gres=gpu:h100:1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem-per-cpu=11000
#SBATCH -t 08:00:00
#SBATCH -o /path/to/hakthon/logs/unet_%j.out
source /path/to/hakthon/env.sh; cd $HK/work/unet; nvidia-smi -L
python -u train.py $HK/data/train $HK/data/$RUN $ARGS
