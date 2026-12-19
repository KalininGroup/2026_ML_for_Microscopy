#!/bin/bash -l
# Linear-response TDDFT (CP2K TDDFPT) escape scans on H-terminated flakes (dft_tddft_flake.py, make_flakes.py).
# One array task per line of curta/${TASKS:-tasks_tddft.txt}: "<si|pristine> <pbe|pbe0>".
# Test (one geometry): sbatch --array=0 --time=00:40:00 --export=ALL,DS=0 curta/tddft.sbatch
#SBATCH --job-name=mh3_td
#SBATCH --array=0-3
#SBATCH --partition=main
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=24
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
module load CP2K/2023.1-foss-2023a
module load ASE/3.23.0-gfbf-2023a
export OMP_NUM_THREADS=1 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader OMPI_MCA_mtl=^psm2,ofi
export OMPI_MCA_osc=^ucx,rdma OMPI_MCA_io=romio321
cd "$SLURM_SUBMIT_DIR"
read -r CASE FUNC < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" curta/${TASKS:-tasks_tddft.txt})
echo "task $SLURM_ARRAY_TASK_ID: $CASE $FUNC on $(hostname)"
python3 -u dft_tddft_flake.py "$CASE" "$FUNC"
