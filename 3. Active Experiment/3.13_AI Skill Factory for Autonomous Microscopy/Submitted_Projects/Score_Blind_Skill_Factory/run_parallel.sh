#!/usr/bin/env bash
# Run 07 once per task (line A), each in its own process, at the same time. Uses the API key (ANTHROPIC_API_KEY in .env).
# With FROM set, each task also gets a line B that continues from that folder's skills and notebooks (07 --from).
#
#   usage  : [FROM=<run folder>] bash run_parallel.sh LOOPS TRIES SEEDS STOP_TIME [TASK ...]
#   example: bash run_parallel.sh 2 3 3 "2026-12-18 09:00"
#            bash run_parallel.sh 1 2 3 "2026-12-18 09:00" center_c2_aperture find_particles
#            FROM=results/factory_runs/start_B bash run_parallel.sh 3 3 3 "2026-12-18 10:00"   (10 runs)
#
# - Without tasks, all five. Line A starts from scratch (the kit's example, or a skill that does nothing).
# - Slots start at 10 and step by 2 (07 uses the twins of slot and slot+1).
# - 30 minutes before STOP_TIME the STOP signal is set. 07 finishes the current try, reviews, adopts and ends.
#   Anything still running at STOP_TIME gets SIGTERM (the twins are cleaned up, but that Loop is not adopted).
# - Records: results/factory_runs/<date-time>_<task>/; screen output: results/factory_runs/_logs/<task>.log.
# - To stop early: touch results/factory_runs/_logs/STOP (finishes the current try, reviews, adopts and ends)
set -u
cd "$(dirname "$0")"
export PATH=$HOME/.local/bin:$PATH

[ $# -ge 4 ] || { sed -n 5,8p "$0"; exit 1; }
LOOPS=$1; TRIES=$2; SEEDS=$3; UNTIL=$4; shift 4
TASKS=("$@")
[ ${#TASKS[@]} -gt 0 ] || TASKS=(center_c2_aperture eucentric_height tem_autofocus find_particles raster_count)

LOGS=results/factory_runs/_logs
GRACE=1800
LEFT=$(( $(date -d "$UNTIL" +%s) - $(date +%s) ))
[ "$LEFT" -gt "$GRACE" ] || { echo "less than 30 minutes until the stop time: $UNTIL"; exit 1; }
[ -f .env ] || { echo "no .env (ANTHROPIC_API_KEY)"; exit 1; }
[ ! -e "$LOGS/STOP" ] || { echo "$LOGS/STOP is still there. If it is left from an earlier run, delete it first"; exit 1; }
[ -z "${FROM:-}" ] || [ -d "$FROM/skills" ] || { echo "FROM=$FROM has no skills/ folder"; exit 1; }
mkdir -p "$LOGS"

echo "# $(date '+%F %T') start loops=$LOOPS tries=$TRIES seeds=$SEEDS stop_time $UNTIL tasks ${TASKS[*]} from ${FROM:-(none)}" >> "$LOGS/pids.txt"

# Set STOP 30 minutes before the stop time
setsid nohup bash -c "sleep $(( LEFT - GRACE )); touch '$LOGS/STOP'" > /dev/null 2>&1 < /dev/null &
echo "stopper pid=$! (sets STOP at $(date -d "@$(( $(date +%s) + LEFT - GRACE ))" '+%F %T'))" | tee -a "$LOGS/pids.txt"

slot=10
start() {   # start one run of 07: start TASK NAME [extra arguments]
  local task=$1 name=$2; shift 2
  setsid nohup timeout -s TERM -k 60 "$LEFT" .venv/bin/python scripts/07_run_factory.py --api-key \
    --tasks "$task" --slot "$slot" --loops "$LOOPS" --tries "$TRIES" --seeds "$SEEDS" --name "$name" "$@" \
    > "$LOGS/$name.log" 2>&1 < /dev/null &
  echo "$name pid=$! slot=$slot" | tee -a "$LOGS/pids.txt"
  slot=$(( slot + 2 ))
  sleep 20   # stagger the first twin starts (numba compilation) so they do not overlap
}

for task in "${TASKS[@]}"; do
  if [ -n "${FROM:-}" ]; then
    start "$task" "${task}_A"
    start "$task" "${task}_B" --from "$FROM"
  else
    start "$task" "$task"
  fi
done
