#!/bin/bash -l
# HSE06 vs PBE single points along the below-threshold DFT-MD kicks (dft_hse_frames.py).
# One array task per line of curta/${TASKS:-tasks_hse.txt}: "<name> <task> <ntasks>".
# Turning points only (start + turning frame): sbatch --array=0-2 --export=ALL,TASKS=tasks_hse_tp.txt,WORK=$HOME/mh3_ff22/hse_work curta/hse.sbatch
# Timing test: sbatch --array=0 --time=01:30:00 --export=ALL,ONE=1 curta/hse.sbatch
#SBATCH --job-name=mh3_hse
#SBATCH --array=0-8
#SBATCH --partition=main
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=24
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
module load CP2K/2023.1-foss-2023a
module load ASE/3.23.0-gfbf-2023a
export OMP_NUM_THREADS=1 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader OMPI_MCA_mtl=^psm2,ofi
export OMPI_MCA_osc=^ucx,rdma OMPI_MCA_io=romio321
cd "$SLURM_SUBMIT_DIR"
read -r NAME T N FR < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" curta/${TASKS:-tasks_hse.txt})
echo "task $SLURM_ARRAY_TASK_ID: $NAME $T/$N frames ${FR:-all} on $(hostname)"
FRAMES=${FR:-} python3 -u dft_hse_frames.py "$NAME" "$T" "$N"
