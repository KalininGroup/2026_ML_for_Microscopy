#!/bin/bash
# Beam-driven MD starting from the movie's first frame (models/film_start.extxyz from film_start.py), fine-tuned MACE v2.
# One array task = one repeat (same start, different impacts). ~3.5 h per repeat on one GPU (measured on an A10G).
# Scavenger partition: a preempted task is requeued and continues from its last finished frame (RESUME=1).
# Submit from ~/mh3_ff22:  sbatch curta/beam_film.sbatch      -> beam_film/beam_md_v2_film_s<seed>.extxyz/.json
# With impacts on hole-edge C too:  sbatch --export=ALL,EDGE=1,TAG=v2_film_edge,NFRAMES=25 curta/beam_film.sbatch
# Environment: the SAC MACE setup (modules PyTorch 2.1.2 + ASE 3.23.0, venv ~/sac_dft/mace_test/venv, mace-torch 0.3.16).
#SBATCH --job-name=mh3_beamfilm
#SBATCH --array=1-4
#SBATCH --partition=scavenger
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --qos=standard
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
module purge
module load PyTorch/2.1.2-foss-2023a-CUDA-12.1.1 ASE/3.23.0-gfbf-2023a
source "$HOME/sac_dft/mace_test/venv/bin/activate"  # mace-torch 0.3.16 venv of the SAC MACE work
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
mkdir -p beam_film && cd beam_film && ln -sfn ../models models
RESUME=1 CALC=mace_ft MACE_MODEL=../handoff_models/mh3_ft_v2.model DEVICE=cuda START=models/film_start.extxyz NFRAMES=${NFRAMES:-50} \
  EDGE=${EDGE:-} TAG=${TAG:-v2_film} python -u ../beam_md.py "$SLURM_ARRAY_TASK_ID"
