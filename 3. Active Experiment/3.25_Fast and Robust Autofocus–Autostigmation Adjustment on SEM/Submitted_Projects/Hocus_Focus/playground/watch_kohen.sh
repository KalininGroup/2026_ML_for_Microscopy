#!/usr/bin/env bash
# Watch Kohen's branches and re-score the playground when they move.
#   nohup ./watch_kohen.sh > logs/watch_kohen.log 2>&1 &      stop with: kill $(cat logs/watch_kohen.pid)
# Every 5 minutes: git fetch (read only) in the clone, compare koandgo/* heads with the last ones seen. When one moves,
# wait until no training or benchmark job is running (and no logs/busy.lock), then run rescore_changed.py at niceness 10
# and write logs/watch_kohen_result.md. Never pushes, never bumps the pins (that is rescore_changed.py --pin, by hand).
# Stops by itself after 12 hours.
cd "$(dirname "$0")"
PY=${PY:-$HOME/Desktop/Applications/Miniconda/bin/python}
REPO=${REPO:-../afas_playground_repo}
STATE=logs/watch_kohen.state
echo $$ > logs/watch_kohen.pid
END=$(( $(date +%s) + 12*3600 ))
heads() { git -C "$REPO" for-each-ref --format='%(refname:short) %(objectname:short)' 'refs/remotes/origin/koandgo/*' | sort; }
git -C "$REPO" fetch -q origin 2>/dev/null
[ -f "$STATE" ] || heads > "$STATE"
echo "$(date '+%F %T') watching: $(tr '\n' ' ' < "$STATE")"
while [ "$(date +%s)" -lt "$END" ]; do
  sleep 300
  git -C "$REPO" fetch -q origin 2>/dev/null || { echo "$(date '+%F %T') fetch failed, will retry"; continue; }
  NOW=$(heads)
  if [ "$NOW" = "$(cat "$STATE")" ]; then echo "$(date '+%F %T') no change"; continue; fi
  echo "$(date '+%F %T') Kohen pushed:"; diff <(cat "$STATE") <(echo "$NOW") | grep '^[<>]'
  while [ -f logs/busy.lock ] || pgrep -f "train_v4_|benchmark.py|timing.py|rescore_changed.py" >/dev/null; do
    echo "$(date '+%F %T') waiting for running training or benchmark jobs"; sleep 60; done
  OUT=logs/watch_kohen_result.md
  { echo "# Kohen pushed ($(date '+%F %T'))"; echo; echo '```'; diff <(cat "$STATE") <(echo "$NOW") | grep '^[<>]'; echo; nice -n 10 "$PY" rescore_changed.py --dry-run; echo '```'; } > "$OUT.part" 2>&1
  { echo; echo "## Re-score"; echo; echo '```'; nice -n 10 "$PY" -W ignore rescore_changed.py --retrain 2>&1 | grep -v '^\[' ; echo "exit code ${PIPESTATUS[0]}"; echo '```'; } >> "$OUT.part"
  mv "$OUT.part" "$OUT"; echo "$NOW" > "$STATE"; echo "$(date '+%F %T') re-score done, see $OUT"
done
echo "$(date '+%F %T') 12 hours up, stopping"; rm -f logs/watch_kohen.pid
