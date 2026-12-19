#!/bin/bash -l
# Held-out DFT-MD validation of the fine-tuned models: single tilted kicks (no bisection) at the directions that
# dominate the 100 kV jump rate, one just below and one just above the fine-tuned v1 threshold.
# One array task per line of curta/tasks_dft_val.txt: "THETA PHI case side E". Output dft_out/dft_*_t*_f*_ot_one_*.json.
# Submit from ~/mh3_ff22:  sbatch curta/dft_val.sbatch
#SBATCH --job-name=mh3_dval
#SBATCH --array=0-3
#SBATCH --partition=main
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=24
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
module load CP2K/2023.1-foss-2023a
module load ASE/3.23.0-gfbf-2023a
export OMP_NUM_THREADS=1 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader OMPI_MCA_mtl=^psm2,ofi
export OMPI_MCA_osc=^ucx,rdma OMPI_MCA_io=romio321
cd "$SLURM_SUBMIT_DIR"
read -r TH PH CASE SIDE E < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" curta/${TASKS:-tasks_dft_val.txt})
echo "task $SLURM_ARRAY_TASK_ID: $CASE $SIDE theta=$TH phi=$PH E=$E on $(hostname)"
THETA=$TH PHI=$PH SCF=ot python3 -u dft_threshold.py "$CASE" "$SIDE" "$E" "$E"
