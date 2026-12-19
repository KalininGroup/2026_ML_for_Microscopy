#!/bin/bash
export PATH=/Users/fabijanpitlovic/Documents/mic-hackathon-3/data-access-a/.venv/bin:$PATH MPLBACKEND=Agg
T0=$(date +%s.%N 2>/dev/null || date +%s)
i=0
while IFS= read -r step; do
  i=$((i+1)); s=$(perl -MTime::HiRes=time -e 'print time')
  $step > log_$i.txt 2>&1; rc=$?
  e=$(perl -MTime::HiRes=time -e 'print time')
  printf "rc=%s %.1f s  %s\n" $rc $(echo "$e - $s" | bc) "$step"
  [ $rc -ne 0 ] && tail -6 log_$i.txt
done <<'S'
ppafm-generate-ljff -i PTCDA.xyz
ppafm-generate-elff-point-charges -i PTCDA.xyz --tip s
ppafm-relaxed-scan -k 0.5 -q -0.10
ppafm-plot-results -k 0.5 -q -0.10 --arange 0.5 2.0 2 --df
S
