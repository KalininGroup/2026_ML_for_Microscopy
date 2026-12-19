#!/usr/bin/env bash
# S2-b development/held-out data for Console Task I: per seed (1) stigmator sweep at the substrate focus, (2) InLens stack + aBSD A-D (2 heights) at the best stigmator.
# Waits for the S2-a seeds 13-20 queue. Seeds 1-4 (development) then 5-8 (held out). Output: data/s2b_new/S2-b_seed<N>/. Finished seeds are skipped.
D=C:/dev/mic3/work/s2/data; O=$D/s2b_new; LOG=$O/s2b_log.txt; mkdir -p $O
[ -z "$NOWAIT" ] && while ! grep -q "SEEDS 13-20 DONE" $D/multidet/multidet_log.txt; do sleep 30; done
cd C:/dev/mic3/MLM3_Challenges/sem_3d_surface; export EDMORE="C:/dev/mic3/EDMORE" S2_WINDOW="-12,14" S2_MAGFIX=1 S2_ABSD=auto
PY=../../.venv/Scripts/python
for sd in ${SEEDS:-1 2 3 4 5 6 7 8}; do
  out=$O/S2-b_seed$sd; [ -f $out/acq.json ] && { echo "$(date +%H:%M:%S) seed $sd exists" >> $LOG; continue; }
  echo "$(date +%H:%M:%S) seed $sd sweep start" >> $LOG
  $PY -I -m s2tools.stigsweep S2-b $sd $out > $out.sweep.log 2>&1; rc=$?
  echo "$(date +%H:%M:%S) seed $sd sweep exit $rc | $(grep -h BEST $out.sweep.log | cut -c1-140)" >> $LOG
  [ -f $out/best_stig.json ] || { echo "$(date +%H:%M:%S) seed $sd no best_stig, skipped" >> $LOG; continue; }
  sx=$(python -c "import json;print(json.load(open('$out/best_stig.json'))['stig_x'])"); sy=$(python -c "import json;print(json.load(open('$out/best_stig.json'))['stig_y'])")
  S2_STIG_X=$sx S2_STIG_Y=$sy $PY -I -m s2tools.acquire S2-b $sd 0.5 $out > $out.log 2>&1
  echo "$(date +%H:%M:%S) seed $sd stack exit $? stig $sx $sy | $(grep -h BASELINE $out.log | cut -c1-140)" >> $LOG
done
echo "$(date +%H:%M:%S) S2-b batch ($SEEDS) DONE" >> $LOG
