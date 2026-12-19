#!/bin/bash
# Ends (which alerts whoever started it) when a supervised training run finishes, needs help, dies or gets very slow.
# usage: scripts/watch_training.sh <run name>
O=runs/sam/models/$1
slow=0
while sleep 60; do
  [ -f "$O/DONE" ] && { echo "FINISHED"; break; }
  [ -f "$O/NEEDS_HELP" ] && { echo "NEEDS HELP: $(cat "$O/NEEDS_HELP")"; break; }
  pgrep -f "train_supervised.py --name $1" > /dev/null || { echo "SUPERVISOR DIED"; break; }
  s=$(grep -E '^step .* s/step' "$O/train.out" | tail -1 | sed -E 's/.* ([0-9]+)\.[0-9]+ s\/step.*/\1/')
  if [ "${s:-0}" -ge 15 ]; then slow=$((slow + 1)); else slow=0; fi
  [ $slow -ge 20 ] && { echo "VERY SLOW: $s s/step for 20 minutes"; break; }
done
tail -5 "$O/supervisor.log"; tail -15 "$O/train.out" | cut -c1-500
