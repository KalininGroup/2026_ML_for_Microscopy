#!/bin/bash
# Unscored sandbox sessions (scripts/sandbox_metrology.py) from a compute node of the UConn Storrs cluster, in the
# Playwright container of scripts/hpc_board.sh. The operator key is read from a local file, sent over SSH on
# standard input and lives only in the job's environment.
#   scripts/sandbox_from_cluster.sh ~/.semtwin_keys/claude-1.key <task,task,...> <seed a>-<seed b> <out folder>
# Prints the job id; the rows appear in runs/board_<job>.out on the cluster. SEMHUNT_METROLOGY_SNAP=0 in the caller's
# environment reaches the job (answers as fitted, not rounded to the generator's steps).
set -euo pipefail
. "$(dirname "$0")/hpc.env" 2>/dev/null || { echo "copy scripts/hpc.env.example to scripts/hpc.env and fill it in" >&2; exit 2; }
KEYFILE=$1; shift
ssh -o ConnectTimeout=25 hpc "IFS= read -r K; cd $SEMHUNT_HPC_DIR && SEMTWIN_API_KEY=\"\$K\" SEMHUNT_METROLOGY_SNAP=${SEMHUNT_METROLOGY_SNAP:-1} NO_PROXY='*' BOARD_CMD=scripts/sandbox_metrology.py sbatch --parsable --account=$SEMHUNT_HPC_ACCOUNT --export=ALL --cpus-per-task=4 --mem=8G --time=00:50:00 scripts/hpc_board.sh $1 $2 --out $3" < "$KEYFILE"
