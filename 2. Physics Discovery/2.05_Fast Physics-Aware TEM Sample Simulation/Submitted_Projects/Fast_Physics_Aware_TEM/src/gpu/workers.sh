#!/bin/bash
# Run a script that shares its work by array index on a machine without SLURM: workers.sh N LOGNAME COMMAND...
N=$1; L=$2; shift 2; D=$(cd "$(dirname "$0")" && pwd); source $D/../../env.sh; export PYTHONPATH=$HK/MLM3_Challenges:$(dirname $D); mkdir -p $HK/logs/$L; cd $D/../unet
export SLURM_ARRAY_TASK_COUNT=$N
for i in $(seq 0 $((N-1))); do SLURM_ARRAY_TASK_ID=$i nice -n 10 "$@" > $HK/logs/$L/$i.out 2>&1 < /dev/null & done
wait; echo "$L finished $(date)" >> $HK/logs/milestones.txt
