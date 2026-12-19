#!/bin/bash
# One run of the solver from a compute node of the UConn Storrs cluster, with the key of the operator who runs it.
#
#   scripts/score_from_cluster.sh <key file> <task> --practice -n 3
#   scripts/score_from_cluster.sh <key file> <task> --scoring --i-understand-one-attempt      (ONE attempt, no restart)
#
# The key is read here, sent over the SSH connection and placed in the job's environment only; it is not written to
# the cluster's disk and is not printed. The job is detached: it finishes even if this connection drops; its output
# is runs/job_<id>.out in the cluster's copy of the package (SEMHUNT_HPC_DIR in scripts/hpc.env, see HANDOFF 9.31).
# SBATCH_ARGS in the environment adds sbatch options, e.g. '--partition=general --exclude=cn[473-479]' when the
# debug partition is full (Dec 16, 16:10: a job waited there for a node).
# OVL=1 in the environment switches on overlapped writes (HANDOFF 9.5 and 9.34: never for cone-angle).
set -euo pipefail
. "$(dirname "$0")/hpc.env" 2>/dev/null || { echo "copy scripts/hpc.env.example to scripts/hpc.env and fill it in" >&2; exit 2; }
KEYFILE="$1"; TASK="$2"; shift 2
[ -r "$KEYFILE" ] || { echo "cannot read the key file $KEYFILE" >&2; exit 2; }
ssh -o ConnectTimeout=25 -o ServerAliveInterval=20 hpc "IFS= read -r K; cd $SEMHUNT_HPC_DIR && J=\$(SEMTWIN_API_KEY=\"\$K\" SEMHUNT_OVERLAP='${OVL:-0}' sbatch --parsable --account=$SEMHUNT_HPC_ACCOUNT --wait --export=ALL ${SBATCH_ARGS:-} scripts/hpc_job.sh $TASK $*); echo \"job \$J\"; cat runs/job_\${J%%;*}.out" < "$KEYFILE"
