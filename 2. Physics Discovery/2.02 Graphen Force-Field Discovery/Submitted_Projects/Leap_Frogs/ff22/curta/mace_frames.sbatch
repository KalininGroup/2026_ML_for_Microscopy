#!/bin/bash
# MACE vs DFT on the DFT single-point frames (xtb_frames.py compute), CPU. METHOD=mace (MACE-MP-0) or mace_ft
# (then MACE_MODEL=ft/models/mh3_ft.model). Submit from ~/mh3_ff22:  sbatch --export=ALL,METHOD=mace curta/mace_frames.sbatch
#SBATCH --job-name=mh3_mcmp
#SBATCH --partition=main
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%j.out
module purge
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1 ASE/3.23.0-gfbf-2023a
source "$HOME/sac_dft/mace_test/venv/bin/activate"
cd "$HOME/mh3_ff22"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
python -u xtb_frames.py compute "${METHOD:-mace}" 0 1
