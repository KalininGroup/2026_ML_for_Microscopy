#!/bin/bash -l
# xTB (tblite) jobs, one array task per line of curta/${TASKS:-tasks_xtb.txt}: "<ENV=val ...> : <script> <args>".
# Environment: the SAC xTB venv (~/sac_dft/xtb_relax/env: tblite 0.7, ASE 3.29), no modules needed.
# Lines 0-23: xtb_frames.py compute (GFN2, GFN1, GFN2 at 3000 K electronic temperature; 8 shards each, ~10 min).
# Lines 24-31: md_threshold.py single kicks, C next to Si, +z (14.5-17.5 eV) and -z (17.5-20.5 eV), ~30-60 min each.
# Submit from ~/mh3_ff22:  sbatch curta/xtb_array.sbatch     Then: env/bin/python xtb_frames.py analyze
#SBATCH --job-name=mh3_xtb
#SBATCH --array=0-31
#SBATCH --partition=main
#SBATCH --qos=standard
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=2G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%A_%a.out
PY="$HOME/sac_dft/xtb_relax/env/bin/python"
cd "$HOME/mh3_ff22"
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK OMP_STACKSIZE=1G
ulimit -s unlimited
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" curta/${TASKS:-tasks_xtb.txt})
VARS=${LINE%% : *}; ARGS=${LINE#* : }
echo "task $SLURM_ARRAY_TASK_ID on $(hostname): $VARS | $ARGS"
env $VARS "$PY" -u $ARGS
