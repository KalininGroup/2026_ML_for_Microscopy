#!/bin/bash
# scripts/tilt_collect.py from a cluster node (see scripts/sandbox_from_cluster.sh for how the key travels).
#   scripts/collect_from_cluster.sh <key file> soimems|photonic <seed a>-<seed b> <out folder>
set -euo pipefail
. "$(dirname "$0")/hpc.env" 2>/dev/null || { echo "copy scripts/hpc.env.example to scripts/hpc.env and fill it in" >&2; exit 2; }
KEYFILE=$1; shift
ssh -o ConnectTimeout=25 hpc "IFS= read -r K; cd $SEMHUNT_HPC_DIR && SEMTWIN_API_KEY=\"\$K\" NO_PROXY='*' BOARD_CMD=scripts/tilt_collect.py sbatch --parsable --account=$SEMHUNT_HPC_ACCOUNT --export=ALL --cpus-per-task=4 --mem=8G --time=00:55:00 scripts/hpc_board.sh $1 $2 $3" < "$KEYFILE"
