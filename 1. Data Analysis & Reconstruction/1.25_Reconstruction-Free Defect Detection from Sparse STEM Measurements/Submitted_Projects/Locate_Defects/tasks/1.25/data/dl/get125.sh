#!/bin/bash
# fetch missing EMSeek WSe2 images one by one with retries
cd "$(dirname "$0")/../data125/atomic_defects/WSe2/image" || exit 1
for round in 1 2 3 4 5 6; do
  for i in $(seq 1 107); do
    [ -s "$i.png" ] && continue
    curl -sfL --retry 3 -m 120 -o "$i.png.part" "https://huggingface.co/datasets/gary23ai/EMSeek/resolve/main/atomic_defects/WSe2/image/$i.png" && mv "$i.png.part" "$i.png" || rm -f "$i.png.part"
  done
done
echo GET_DONE $(ls *.png | wc -l)
