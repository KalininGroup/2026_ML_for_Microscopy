#!/bin/bash
#SBATCH -J hk_beam
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p acc_short
#SBATCH --gres=gpu:rtx6000:1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH --mem-per-cpu=6000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/beam_%j.out
source /path/to/hakthon/env.sh; cd $HK/work/unet; nvidia-smi -L
python -u beamnet.py train $HK/data/beamnet ${MIN:-7}
