#!/bin/bash
# ft_data.py on a GPU (it runs MACE: thermal MD in select, E0s and baseline errors in collect).
#   sbatch --export=ALL,MODE=select curta/ft_prep.sbatch    -> ft/frames.extxyz   (then curta/dft_sp.sbatch)
#   sbatch --export=ALL,MODE=collect curta/ft_prep.sbatch   -> ft/train.extxyz, ft/test.extxyz, ft/e0s.txt (then curta/ft_train.sbatch)
#SBATCH --job-name=mh3_ftprep
#SBATCH --partition=gpu,scavenger
#SBATCH --qos=standard
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
module purge
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1 ASE/3.23.0-gfbf-2023a
source "$HOME/sac_dft/mace_test/venv/bin/activate"
cd "$HOME/mh3_ff22"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
DEVICE=cuda python -u ft_data.py "${MODE:?set MODE=select or collect}"
