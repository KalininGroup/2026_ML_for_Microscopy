#!/bin/bash -l
# DFT-MD (CP2K 2023.1, PBE) displacement thresholds for the straight kicks: does the +2.57 eV MACE offset hold next
# to the Si? One array task per line of curta/dft_tasks.txt (case side Elo Ehi); bisection runs one after another
# and resume after a time-out (md_thr_dft_*.json). Outputs: md_thr_dft_*.json, dft_out/*.out|_pos.xyz|.ener.
# Timing test (one short run per task):  sbatch --array=0 --time=00:30:00 --export=ALL,STEPS=20,ONE=1 curta/dft_array.sbatch
# Full run:                              sbatch curta/dft_array.sbatch
#SBATCH --job-name=mh3_dft
#SBATCH --array=0-2
#SBATCH --partition=main
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=24
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%A_%a.out
module load CP2K/2023.1-foss-2023a
module load ASE/3.23.0-gfbf-2023a
export OMP_NUM_THREADS=1 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader OMPI_MCA_mtl=^psm2,ofi
export OMPI_MCA_osc=^ucx,rdma OMPI_MCA_io=romio321
cd "$SLURM_SUBMIT_DIR"
read -r CASE SIDE ELO EHI < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" curta/dft_tasks.txt)
echo "task $SLURM_ARRAY_TASK_ID: $CASE $SIDE [$ELO, $EHI] on $(hostname), STEPS=${STEPS:-480}"
if [ -n "$ONE" ]; then
    python3 dft_threshold.py "$CASE" "$SIDE" "$ELO" "$ELO"
else
    python3 dft_threshold.py "$CASE" "$SIDE" "$ELO" "$EHI"
fi
