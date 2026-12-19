#!/bin/bash -l
# Static excited-state DFT scan (dft_excite_scan.py): pull the kicked C out by d = 0, 1.5, 2.5, 4, 6 Å in the ground
# state, with hot electrons (T_el 5000 / 10000 K) and with two electrons removed; pristine C and the C next to Si.
# One array task per line of curta/tasks_excite.txt (case state); each task runs its 5 single points, resumable.
# Submit from ~/mh3_ff22:  sbatch curta/excite.sbatch
#SBATCH --job-name=mh3_exc
#SBATCH --array=0-7
#SBATCH --partition=main
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=24
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
module load CP2K/2023.1-foss-2023a
module load ASE/3.23.0-gfbf-2023a
export OMP_NUM_THREADS=1 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader OMPI_MCA_mtl=^psm2,ofi
export OMPI_MCA_osc=^ucx,rdma OMPI_MCA_io=romio321
cd "$SLURM_SUBMIT_DIR"
read -r CASE STATE < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" curta/tasks_excite.txt)
echo "task $SLURM_ARRAY_TASK_ID: $CASE $STATE on $(hostname)"
python3 -u dft_excite_scan.py "$CASE" "$STATE"
