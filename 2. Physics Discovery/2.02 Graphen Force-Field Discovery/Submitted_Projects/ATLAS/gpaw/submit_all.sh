#!/bin/bash
# Submit relax + rattle for structures on the Slurm cluster. Rattle waits for its relax to finish.
#
#   bash submit_all.sh                  all five structures
#   bash submit_all.sh SiC3             only the ones you name
#   bash submit_all.sh SiC3 --relax-only
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs

relax_only=false
names=()
for arg in "$@"; do
    if [[ "$arg" == "--relax-only" ]]; then relax_only=true; else names+=("$arg"); fi
done
(( ${#names[@]} > 0 )) || read -r -a names <<< "$(python3 -c 'import settings; print(*settings.STRUCTURES)')"

for name in "${names[@]}"; do
    rid=$(sbatch --parsable --job-name="relax_${name}" job.sh relax.py "$name")
    echo "relax  ${name}: job ${rid}"
    if ! $relax_only; then
        tid=$(sbatch --parsable --dependency=afterok:"$rid" --job-name="rattle_${name}" job.sh rattle.py "$name")
        echo "rattle ${name}: job ${tid} (starts after ${rid})"
    fi
done
echo "Check with:  squeue -u \$USER     and     tail -f logs/bfgs_<structure>.log"
