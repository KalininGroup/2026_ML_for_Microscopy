#!/bin/zsh
# Usage: soi_batch.sh task seeds outprefix cfg1 [cfg2 ...]   (one peval at a time, -j 2)
task=$1; seeds=$2; pre=$3; shift 3
i=0
for cfg in "$@"; do
  i=$((i+1))
  echo "### $cfg" > ${pre}_$i.txt
  .venv/bin/python scripts/peval.py $task --seeds $seeds -j 2 --cfg "$cfg" >> ${pre}_$i.txt 2>&1
done
