#!/bin/bash
# One detached run of the solver on a compute node of the UConn Storrs cluster (Dec 16: 0.105 to 0.116 s a call
# from there against 0.144 s at best from the Mac, and a steady line; see HANDOFF 9.31).
#
# Submit from the copy of the package on scratch, with the operator key in the environment of the submitting shell
# only (it is handed to the job by --export and is never written to a file there):
#
#   cat ~/.semtwin_keys/<key file> | ssh hpc 'IFS= read -r K; cd <the package's folder> &&
#       SEMTWIN_API_KEY="$K" sbatch --account=<account> --export=ALL scripts/hpc_job.sh <task> --practice -n 3'
#
# The arguments are those of `python -m semhunt.run`. A scoring run is `<task> --scoring --i-understand-one-attempt`
# and is the user's decision, task by task. The job does not depend on the connection it was submitted over.
#SBATCH --partition=debug
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --nodes=1
#SBATCH --time=00:20:00
#SBATCH --mem=6G
#SBATCH --job-name=semhunt
#SBATCH --output=runs/job_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
export PYTHONPATH=src
echo "node $(hostname | cut -d. -f1), $(date '+%Y-%m-%d %H:%M:%S'), arguments: $*"
./venv/bin/python -m semhunt.run "$@"
