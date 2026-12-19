#!/bin/bash
# Record shot lists one after another, waiting out a busy server and resuming where it stopped.
# usage: scripts/record_all.sh <output root> <wait-for-file or -> <specimen>...   (uses segmentation/shots/<specimen>-train.json)
out=$1; wait_for=$2; shift 2
if [ "$wait_for" != "-" ]; then until grep -qE "RECORDED|stopped" "$wait_for"; do sleep 5; done; fi
for sp in "$@"; do
  for i in $(seq 1 30); do
    log=$out/$sp-$i.log
    if PYTHONPATH=src uv run python scripts/scout.py "segmentation/shots/$sp-train.json" "$out" > "$log" 2>&1; then
      echo "$sp RECORDED on try $i"; break
    fi
    tail -5 "$log"
    grep -qE "50[234]|busy|Timeout|Transport|Connect" "$log" || { echo "$sp stopped: unexpected error"; break; }
    sleep 120
  done
done
