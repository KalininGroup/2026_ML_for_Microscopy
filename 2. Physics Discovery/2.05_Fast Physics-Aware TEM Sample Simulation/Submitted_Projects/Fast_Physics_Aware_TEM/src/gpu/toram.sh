#!/bin/bash
# toram.sh SUBFOLDER... : copy training data to the memory disk (the hard disk is far too slow for random reads)
D=$(cd "$(dirname "$0")" && pwd)/../../data; R=/dev/shm/hakthon_$USER
for d in "$@"; do mkdir -p $R/$d; nice -n 10 rsync -a --exclude="*.tmp*" $D/$d/ $R/$d/; echo "toram $d $(du -sh $R/$d | cut -f1) $(date)" >> $D/../logs/milestones.txt; done
