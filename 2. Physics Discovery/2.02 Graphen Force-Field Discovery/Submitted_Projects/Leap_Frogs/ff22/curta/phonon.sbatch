#!/bin/bash
# MACE finite-difference Hessian -> out-of-plane velocity spread of the C next to Si (phonon_vz.py).
#SBATCH --job-name=mh3_phon
#SBATCH --partition=gpu,scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --qos=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
module purge
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1 ASE/3.23.0-gfbf-2023a
cd "$HOME/mh3_ff22"
source "$HOME/sac_dft/mace_test/venv/bin/activate"  # mace-torch 0.3.16 venv of the SAC MACE work
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
DEVICE=cuda python phonon_vz.py
