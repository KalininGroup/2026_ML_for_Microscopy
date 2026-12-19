#!/bin/bash
# MACE displacement-threshold bisections, one array task per line of tasks.txt (case side theta phi Elo Ehi).
# Environment: the SAC MACE setup (modules PyTorch 2.1.2 + ASE 3.23.0, venv ~/sac_dft/mace_test/venv, mace-torch 0.3.16).
# scavenger is preemptible: a preempted task is requeued and reruns its bisection from the start (a few min).
# Submit from ~/mh3_ff22:  sbatch curta/md_array.sbatch
# Threshold spread (7th column = snapshot index): sbatch --array=0-23%8 --export=ALL,TASKS=tasks_spread.txt,RES=0.1 curta/md_array.sbatch
# Fine-tuned MACE (validation): sbatch --array=0-2 --export=ALL,TASKS=tasks_ft.txt,CALC=mace_ft,MACE_MODEL=ft/models/mh3_ft.model curta/md_array.sbatch
#SBATCH --job-name=mh3_ethr
#SBATCH --array=0-20%8
#SBATCH --partition=gpu,scavenger
#SBATCH --requeue
#SBATCH --gres=gpu:1
#SBATCH --qos=standard
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
module purge
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1 ASE/3.23.0-gfbf-2023a
source "$HOME/sac_dft/mace_test/venv/bin/activate"  # mace-torch 0.3.16 venv of the SAC MACE work
cd "$HOME/mh3_ff22"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
read -r case side theta phi lo hi snap < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" curta/${TASKS:-tasks.txt})
echo "task $SLURM_ARRAY_TASK_ID: $case $side theta=$theta phi=$phi bracket $lo-$hi snap=${snap:-none} on $(hostname)"
SNAP=${snap:-} THETA=$theta PHI=$phi DEVICE=cuda python md_threshold.py "$case" "$side" "$lo" "$hi"
