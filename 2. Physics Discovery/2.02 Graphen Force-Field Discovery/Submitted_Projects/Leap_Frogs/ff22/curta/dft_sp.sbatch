#!/bin/bash -l
# DFT single points (CP2K 2023.1, PBE, energies + forces) for the MACE fine-tuning frames ft/frames.extxyz
# (ft_data.py select). Task i does the frames with fid % NTASKS == i; resumable (skips converged ft/sp/*.extxyz).
# Test (first frame of task 0, timing + parser):  sbatch --array=0 --time=00:30:00 --export=ALL,ONE=1 curta/dft_sp.sbatch
# Full run:                                        sbatch curta/dft_sp.sbatch
# Then: python ft_data.py collect   (writes ft/train.extxyz, ft/e0s.txt)
#SBATCH --job-name=mh3_sp
#SBATCH --array=0-7
#SBATCH --partition=main
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=24
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
module load CP2K/2023.1-foss-2023a
module load ASE/3.23.0-gfbf-2023a
export OMP_NUM_THREADS=1 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader OMPI_MCA_mtl=^psm2,ofi
export OMPI_MCA_osc=^ucx,rdma OMPI_MCA_io=romio321
cd "$SLURM_SUBMIT_DIR"
NT=$((SLURM_ARRAY_TASK_MAX + 1))
echo "task $SLURM_ARRAY_TASK_ID of $NT on $(hostname)"
python3 dft_singlepoint.py "$SLURM_ARRAY_TASK_ID" "$NT" ${ONE:+1}
