#!/bin/bash
# One 120 fs MD run (si_nb, +z, 18 eV) to check the environment and time a run before the array.
#SBATCH --job-name=mh3_test
#SBATCH --partition=gpu,scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --qos=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
module purge
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1 ASE/3.23.0-gfbf-2023a
source "$HOME/sac_dft/mace_test/venv/bin/activate"  # mace-torch 0.3.16 venv of the SAC MACE work
cd "$HOME/mh3_ff22"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
nvidia-smi -L
DEVICE=cuda python md_threshold.py si_nb 1 18 18
