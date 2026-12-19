#!/bin/bash -l
# Spin-unrestricted (UKS) DFT tests for the pristine threshold, one array task each (same resources):
#   0: dft_spin_scan.py - static E_UKS - E_RKS as the kicked C is pulled out (d = 0..6 A); tests MAGNETIZATION
#   1: timing, UKS MD with OT (multiplicity 3), 20 steps at 22 eV   (dft_threshold.py SPIN=1 SCF=ot STEPS=20)
#   2: timing, UKS MD with diagonalisation + smearing (free moment), 20 steps at 22 eV
# Submit from ~/mh3_ff22: sbatch curta/spin_test.sbatch   (48 GB: UKS needs ~2x the RKS memory; 16 GB was killed)
# UKS part of the scan only: sbatch --array=0 --export=ALL,ONLY=uks,OUT=spin_scan_uks.json curta/spin_test.sbatch
#SBATCH --job-name=mh3_spin
#SBATCH --array=0-2
#SBATCH --partition=main
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=24
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
module load CP2K/2023.1-foss-2023a
module load ASE/3.23.0-gfbf-2023a
export OMP_NUM_THREADS=1 OMPI_MCA_pml=ob1 OMPI_MCA_btl=self,vader OMPI_MCA_mtl=^psm2,ofi
export OMPI_MCA_osc=^ucx,rdma OMPI_MCA_io=romio321
cd "$SLURM_SUBMIT_DIR"
echo "task $SLURM_ARRAY_TASK_ID on $(hostname)"
case $SLURM_ARRAY_TASK_ID in
    0) python3 -u dft_spin_scan.py ;;
    1) SPIN=1 SCF=ot STEPS=20 python3 -u dft_threshold.py pristine 1 22 22 ;;
    2) SPIN=1 SCF=diag STEPS=20 python3 -u dft_threshold.py pristine 1 22 22 ;;
esac
